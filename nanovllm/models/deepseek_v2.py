"""Single-card DeepSeek-V2-Lite model with the expanded KV discovery baseline."""

import math

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from flash_attn import flash_attn_varlen_func
from nanovllm.utils.context import get_context
from nanovllm.layers.attention import Attention
from nanovllm.layers.embed_head import ParallelLMHead


class RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        z = x.float()
        return self.weight * (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + self.eps)).to(x.dtype)


class Rotary(nn.Module):
    def __init__(self, cfg, max_len):
        super().__init__()
        dim = cfg.qk_rope_head_dim
        inv = cfg.rope_theta ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        rope = cfg.rope_scaling
        amplitude, self.attention_scale = 1., 1.
        if rope:
            if rope.get('rope_type', rope.get('type')) != 'yarn':
                raise ValueError('DeepSeek V2 Lite expects YaRN')
            factor = rope['factor']
            original = rope['original_max_position_embeddings']

            def correction(rotations):
                return dim * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(cfg.rope_theta))

            low = max(0, math.floor(correction(rope['beta_fast'])))
            high = min(dim - 1, math.ceil(correction(rope['beta_slow'])))
            ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, .001)).clamp(0, 1)
            inv = inv * (1 - ramp) + inv / factor * ramp
            gain = .1 * math.log(max(1, factor))
            all_gain = 1 + gain * rope['mscale_all_dim']
            amplitude = (1 + gain * rope['mscale']) / all_gain
            self.attention_scale = all_gain ** 2
        phase = torch.outer(torch.arange(max_len, dtype=torch.float32), inv)
        phase = torch.cat((phase, phase), dim=-1)
        self.register_buffer('cos', (phase.cos() * amplitude).to(torch.get_default_dtype()), persistent=False)
        self.register_buffer('sin', (phase.sin() * amplitude).to(torch.get_default_dtype()), persistent=False)

    def forward(self, x, positions):
        a, b = x[..., ::2], x[..., 1::2]
        return torch.cat((a, b), -1) * self.cos[positions, None] + torch.cat((-b, a), -1) * self.sin[positions, None]


class V2Attention(nn.Module):
    def __init__(self, cfg, max_len):
        super().__init__()
        self.heads = cfg.num_attention_heads
        self.nope, self.rope, self.value, self.rank = (
            cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim, cfg.kv_lora_rank,
        )
        self.q_proj = nn.Linear(cfg.hidden_size, self.heads * (self.nope + self.rope), bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(cfg.hidden_size, self.rank + self.rope, bias=False)
        self.kv_a_layernorm = RMSNorm(self.rank, cfg.rms_norm_eps)
        self.kv_b_proj = nn.Linear(self.rank, self.heads * (self.nope + self.value), bias=False)
        self.o_proj = nn.Linear(self.heads * self.value, cfg.hidden_size, bias=False)
        self.rotary = Rotary(cfg, max_len)
        self.scale = (self.nope + self.rope) ** -.5 * self.rotary.attention_scale
        self.attn = Attention(self.heads, self.nope + self.rope, self.scale, self.heads)

    def expand(self, latent, rope):
        k, v = self.kv_b_proj(latent).view(-1, self.heads, self.nope + self.value).split((self.nope, self.value), -1)
        return torch.cat((k, rope.expand(-1, self.heads, -1)), -1), F.pad(v, (0, self.nope + self.rope - self.value))

    def attend_latent(self, q, qr, positions, ctx):
        cache = self.latent_cache
        page_size = cache.size(1)
        nk = torch.arange(ctx.block_tables.size(1) * page_size, device=q.device)
        if ctx.is_prefill:
            q_lengths = ctx.cu_seqlens_q.diff()
            rows = torch.repeat_interleave(torch.arange(q_lengths.numel(), device=q.device), q_lengths, output_size=q.size(0))
        else:
            rows = torch.arange(q.size(0), device=q.device)
        wk, wv = self.kv_b_proj.weight.view(self.heads, self.nope + self.value, self.rank).split((self.nope, self.value), 1)
        absorbed = torch.cat((torch.einsum('thd,hdr->thr', q, wk), qr), -1)
        outputs = []
        # Bound the gather workspace. Prefix hits use the same causal mask as decode.
        for start in range(0, q.size(0), 8):
            stop = start + 8
            pages = ctx.block_tables[rows[start:stop]].long().clamp_min(0)
            gathered = cache[pages].flatten(1, 2)
            scores = torch.bmm(absorbed[start:stop], gathered.transpose(1, 2)).float() * self.scale
            scores.masked_fill_(nk[None, None] > positions[start:stop, None, None], -torch.inf)
            # Unused pages can contain NaN or Inf. Mask their values before GEMM as well.
            values = gathered[..., :self.rank].masked_fill(nk[None, :, None] > positions[start:stop, None, None], 0)
            outputs.append(torch.bmm(scores.softmax(-1).to(q.dtype), values))
        return torch.einsum('thr,hdr->thd', torch.cat(outputs), wv)

    def forward(self, x, positions):
        q, qr = self.q_proj(x).view(-1, self.heads, self.nope + self.rope).split((self.nope, self.rope), -1)
        latent, kr = self.kv_a_proj_with_mqa(x).split((self.rank, self.rope), -1)
        qr, kr = self.rotary(qr, positions), self.rotary(kr[:, None], positions)
        latent = self.kv_a_layernorm(latent)
        ctx = get_context()
        if getattr(self, 'use_latent', False):
            if hasattr(self, 'latent_cache'):
                slots = ctx.slot_mapping.long()
                self.latent_cache.view(-1, self.rank + self.rope).index_copy_(
                    0, slots, torch.cat((latent, kr[:, 0]), -1),
                )
            if ctx.is_prefill and ctx.block_tables is None:
                k, v = self.expand(latent, kr)
                y = flash_attn_varlen_func(
                    torch.cat((q, qr), -1), k, v, ctx.cu_seqlens_q, ctx.cu_seqlens_k,
                    ctx.max_seqlen_q, ctx.max_seqlen_k, softmax_scale=self.scale, causal=True,
                )[..., :self.value]
            else:
                y = self.attend_latent(q, qr, positions, ctx)
        else:
            k, v = self.expand(latent, kr)
            y = self.attn(torch.cat((q, qr), -1), k, v)[..., :self.value]
        return self.o_proj(y.reshape(-1, self.heads * self.value))


class MLP(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoE(nn.Module):
    def __init__(self, cfg, expert_group=None):
        super().__init__()
        self.gate = nn.Linear(cfg.hidden_size, cfg.n_routed_experts, bias=False)
        self.expert_group = expert_group
        size = 1 if expert_group is None else expert_group.size()
        rank = 0 if expert_group is None else expert_group.rank()
        self.num_local_experts = cfg.n_routed_experts // size
        start = rank * self.num_local_experts
        local = [MLP(cfg.hidden_size, cfg.moe_intermediate_size) for _ in range(self.num_local_experts)]
        self.experts = (nn.ModuleList(local) if expert_group is None else
                        nn.ModuleDict({str(start + i): expert for i, expert in enumerate(local)}))
        self.shared_experts = MLP(cfg.hidden_size, cfg.moe_intermediate_size * cfg.n_shared_experts)
        self.top_k = cfg.num_experts_per_tok
        self.normalize = cfg.norm_topk_prob
        self.scaling = cfg.routed_scaling_factor
        self.physical_to_logical = None
        self.replicas = None

    def route(self, x):
        scores = F.linear(x.float(), self.gate.weight.float()).softmax(-1)
        weights, indices = scores.topk(self.top_k, sorted=False)
        if self.top_k > 1 and self.normalize:
            weights = weights / weights.sum(-1, keepdim=True)
        else:
            weights = weights * self.scaling
        return weights, indices

    def route_physical(self, indices):
        from nanovllm.engine.expert_placement import physical_routes

        logical = indices.flatten()
        counts = torch.bincount(logical, minlength=self.replicas.size(0))
        world, rank = self.expert_group.size(), self.expert_group.rank()
        all_counts = torch.empty((world, counts.numel()), dtype=counts.dtype, device=counts.device)
        dist.all_gather_into_tensor(all_counts.flatten(), counts, group=self.expert_group)
        offsets = all_counts[:rank].sum(0)
        return physical_routes(indices, self.replicas, offsets)

    def forward(self, x):
        weights, indices = self.route(x)
        if hasattr(self, 'grouped'):
            if self.expert_group is not None:
                from nanovllm.layers.expert_parallel import expert_parallel_forward

                if self.physical_to_logical is not None:
                    indices = self.route_physical(indices)
                    routed = expert_parallel_forward(x, weights, indices, self.grouped,
                                                     len(self.grouped.up),
                                                     self.expert_group)
                else:
                    routed = expert_parallel_forward(x, weights, indices, self.grouped,
                                                     self.num_local_experts, self.expert_group)
            else:
                routed = self.grouped(x, weights, indices)
            return routed + self.shared_experts(x)
        routed = torch.empty((*indices.shape, x.size(-1)), dtype=x.dtype, device=x.device)
        for expert_id, expert in enumerate(self.experts):
            rows, slots = torch.where(indices == expert_id)
            if rows.numel():
                routed[rows, slots] = expert(x[rows])
        mixed = (routed.float() * weights[..., None]).sum(1).to(x.dtype)
        return mixed + self.shared_experts(x)


class DecoderLayer(nn.Module):
    def __init__(self, cfg, max_len, idx, expert_group=None):
        super().__init__()
        self.self_attn = V2Attention(cfg, max_len)
        use_moe = cfg.n_routed_experts and idx >= cfg.first_k_dense_replace and idx % cfg.moe_layer_freq == 0
        self.mlp = MoE(cfg, expert_group) if use_moe else MLP(cfg.hidden_size, cfg.intermediate_size)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x, positions):
        x = x + self.self_attn(self.input_layernorm(x), positions)
        return x + self.mlp(self.post_attention_layernorm(x))


class V2Model(nn.Module):
    def __init__(self, cfg, max_len, expert_group=None):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg, max_len, i, expert_group) for i in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, input_ids, positions):
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x, positions)
        return self.norm(x)


class V2ForCausalLM(nn.Module):
    def __init__(self, cfg, max_len, cache_layout, expert_group=None):
        super().__init__()
        if cfg.q_lora_rank is not None or cfg.topk_method != 'greedy' or cfg.scoring_func != 'softmax':
            raise ValueError('only DeepSeek-V2-Lite architecture is supported')
        self.model = V2Model(cfg, max_len, expert_group)
        self.expert_bounds = None
        if expert_group is not None:
            local_count = cfg.n_routed_experts // expert_group.size()
            start = expert_group.rank() * local_count
            self.expert_bounds = (start, start + local_count)
        if cache_layout not in ('expanded', 'latent'):
            raise ValueError('mla_cache must be expanded or latent')
        for layer in self.model.layers:
            layer.self_attn.use_latent = cache_layout == 'latent'
        self.lm_head = ParallelLMHead(cfg.vocab_size, cfg.hidden_size, replicated=expert_group is not None)

    def configure_experts(self, backend):
        if backend not in ('grouped', 'loop'):
            raise ValueError('moe_backend must be grouped or loop')
        if backend == 'grouped':
            from nanovllm.layers.grouped_moe import GroupedExperts

            for layer in self.model.layers:
                if isinstance(layer.mlp, MoE):
                    experts = layer.mlp.experts
                    if isinstance(experts, nn.ModuleDict):
                        experts = list(experts.values())
                    layer.mlp.grouped = GroupedExperts(experts)
                    del layer.mlp.experts

    def configure_fp8(self, attention, mlp):
        if attention or mlp:
            from nanovllm.layers.fp8 import FP8Linear

        for layer in self.model.layers:
            if attention:
                for name in ('q_proj', 'o_proj'):
                    setattr(layer.self_attn, name, FP8Linear(getattr(layer.self_attn, name)))
            if mlp:
                linear_mlp = layer.mlp
                if isinstance(layer.mlp, MoE):
                    if not hasattr(layer.mlp, 'grouped'):
                        raise ValueError('FP8 experts require the grouped backend')
                    layer.mlp.grouped.quantize()
                    linear_mlp = layer.mlp.shared_experts
                for name in ('gate_proj', 'up_proj', 'down_proj'):
                    setattr(linear_mlp, name, FP8Linear(getattr(linear_mlp, name)))

    def forward(self, input_ids, positions):
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states):
        return self.lm_head(hidden_states)
