import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file
from torch import nn

from nanovllm.layers.attention import Attention
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.rotary_embedding import RotaryEmbedding


class EagleAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.hidden_size
        self.head_dim = config.head_dim
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.q_proj = nn.Linear(2 * hidden, self.heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(2 * hidden, self.kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(2 * hidden, self.kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, hidden, bias=False)
        self.rotary = RotaryEmbedding(self.head_dim, self.head_dim, config.max_position_embeddings, config.rope_theta)
        self.attention = Attention(self.heads, self.head_dim, self.head_dim ** -0.5, self.kv_heads)

    def forward(self, hidden, positions):
        q = self.q_proj(hidden).unflatten(-1, (self.heads, self.head_dim))
        k = self.k_proj(hidden).unflatten(-1, (self.kv_heads, self.head_dim))
        v = self.v_proj(hidden).unflatten(-1, (self.kv_heads, self.head_dim))
        q, k = self.rotary(positions, q, k)
        output = self.attention(q, k, v)
        return self.o_proj(output.reshape(hidden.shape[0], -1))


class EagleMLP(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, hidden):
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


class EagleLayer(nn.Module):
    def __init__(self, config, norm_before_residual):
        super().__init__()
        hidden, eps = config.hidden_size, config.rms_norm_eps
        self.hidden_norm = RMSNorm(hidden, eps)
        self.input_layernorm = RMSNorm(hidden, eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps)
        self.self_attn = EagleAttention(config)
        self.mlp = EagleMLP(hidden, config.intermediate_size)
        self.norm_before_residual = norm_before_residual

    def forward(self, embeds, hidden, positions):
        normalized = self.hidden_norm(hidden)
        residual = normalized if self.norm_before_residual else hidden
        attention_input = torch.cat((self.input_layernorm(embeds), normalized), dim=-1)
        hidden = residual + self.self_attn(attention_input, positions)
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class Eagle3(nn.Module):
    """Single-layer RedHatAI Qwen3 EAGLE-3 drafter with a separate paged KV cache."""

    def __init__(self, config):
        super().__init__()
        layer = SimpleNamespace(**config['transformer_layer_config'])
        if layer.num_hidden_layers != 1 or layer.attention_bias or layer.mlp_bias or layer.rope_scaling is not None:
            raise ValueError('unsupported EAGLE-3 checkpoint layout')
        hidden = layer.hidden_size
        self.embed_tokens = nn.Embedding(layer.vocab_size, hidden)
        self.fc = nn.Linear(3 * hidden, hidden, bias=False)
        self.layers = nn.ModuleList([EagleLayer(layer, config['norm_before_residual'])])
        self.norm = RMSNorm(hidden, layer.rms_norm_eps)
        self.lm_head = nn.Linear(hidden, config['draft_vocab_size'], bias=False)
        self.register_buffer('d2t', torch.empty(config['draft_vocab_size'], dtype=torch.long))
        self.register_buffer('t2d', torch.empty(layer.vocab_size, dtype=torch.bool))
        self.hidden_size = hidden
        self.kv_heads = layer.num_key_value_heads
        self.head_dim = layer.head_dim

    @classmethod
    def load(cls, path, *, device):
        path = Path(path)
        config = json.loads((path / 'config.json').read_text(encoding='utf8'))
        with torch.device('meta'):
            model = cls(config)
        state = load_file(path / 'model.safetensors', device=str(device))
        model.load_state_dict(state, assign=True)
        # RoPE is derived from the config and has no checkpoint entry.
        attn = model.layers[0].self_attn
        layer = config['transformer_layer_config']
        with torch.device(device):
            attn.rotary = RotaryEmbedding(attn.head_dim, attn.head_dim, layer['max_position_embeddings'], layer['rope_theta'])
        return model.eval()

    def set_cache(self, cache):
        attention = self.layers[0].self_attn.attention
        attention.k_cache, attention.v_cache = cache.unbind(0)

    def forward(self, tokens, positions, hidden):
        if hidden.shape[-1] != self.hidden_size:
            hidden = self.fc(hidden)
        hidden = self.layers[0](self.embed_tokens(tokens), hidden, positions)
        return self.lm_head(self.norm(hidden)), hidden

    def target_token_ids(self, draft_token_ids):
        return draft_token_ids + self.d2t[draft_token_ids]
