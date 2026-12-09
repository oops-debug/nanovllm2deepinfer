import os
import pickle
import numpy as np
import torch
import torch.distributed as dist
from time import perf_counter
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.input_buffers import InputBuffer
from nanovllm.engine.parallel_groups import even_average_blocks, process_groups
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        rendezvous = os.environ.get("NANOVLLM_RENDEZVOUS", "tcp://localhost:2333")
        self.expert_group = None
        if config.expert_parallel_size > 1:
            torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
            dist.init_process_group('gloo', world_size=config.expert_parallel_size)
            ranks = process_groups(config.expert_parallel_size, config.expert_parallel_size, 1)['ep'][0]
            self.expert_group = dist.new_group(ranks, backend='nccl')
        else:
            dist.init_process_group("nccl", rendezvous, world_size=self.world_size, rank=rank)
            torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        if hf_config.model_type == 'deepseek_v2':
            from nanovllm.models.deepseek_v2 import V2ForCausalLM
            self.model = V2ForCausalLM(hf_config, config.max_model_len, config.mla_cache, self.expert_group)
        else:
            self.model = Qwen3ForCausalLM(hf_config)
        load_model(self.model, config.model)
        if hf_config.model_type == 'deepseek_v2':
            self.model.configure_experts(config.moe_backend)
            self.model.configure_fp8(config.fp8_attn, config.fp8_mlp)
        if config.batch_invariant:
            from nanovllm.layers.attention import Attention
            from nanovllm.layers.embed_head import ParallelLMHead
            from nanovllm.layers.linear import LinearBase

            for module in self.model.modules():
                if isinstance(module, (Attention, ParallelLMHead, LinearBase)):
                    module.batch_invariant = True
        self.sampler = Sampler()
        self.cuda_events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        self.init_input_buffers()
        self.warmup_model()
        self.speculative = None
        if config.draft_model is not None:
            from nanovllm.engine.speculative import SpeculativeRunner

            self.speculative = SpeculativeRunner(self, config.draft_model, config.speculative_depth)
        self.allocate_kv_cache()
        if self.expert_group is not None:
            self.placeholder = Sequence([0])
            self.placeholder.num_scheduled_tokens = 1
        if config.speculative_adaptive:
            self.speculative.profile_budget()
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        if hf_config.model_type == 'deepseek_v2':
            # Release idle warmup slabs before subtracting the peak activation allowance.
            torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        if hf_config.model_type == 'deepseek_v2':
            head_dim = hf_config.qk_nope_head_dim + hf_config.qk_rope_head_dim
        if hf_config.model_type == 'deepseek_v2' and config.mla_cache == 'latent':
            width = hf_config.kv_lora_rank + hf_config.qk_rope_head_dim
            block_bytes = hf_config.num_hidden_layers * self.block_size * width * hf_config.dtype.itemsize
            config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
            if self.expert_group is not None:
                blocks = torch.tensor(config.num_kvcache_blocks, device='cpu')
                dist.all_reduce(blocks)
                config.num_kvcache_blocks = even_average_blocks(blocks.item(), config.expert_parallel_size) - 1
            assert config.num_kvcache_blocks > 0
            pages = config.num_kvcache_blocks + (self.expert_group is not None)
            self.kv_cache = torch.empty(1, hf_config.num_hidden_layers, pages, self.block_size, width)
            for cache, layer in zip(self.kv_cache[0], self.model.model.layers, strict=True):
                layer.self_attn.latent_cache = cache
            return
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def init_input_buffers(self):
        config = self.config
        tokens = max(config.max_num_batched_tokens, config.max_num_seqs)
        seqs = config.max_num_seqs
        blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        device = torch.device("cuda", torch.cuda.current_device())
        self.input_ids = InputBuffer((tokens,), torch.int64, device)
        self.input_positions = InputBuffer((tokens,), torch.int64, device)
        self.slots = InputBuffer((tokens,), torch.int32, device)
        self.lengths = InputBuffer((2 * (seqs + 1),), torch.int32, device)
        self.tables = InputBuffer((seqs, blocks), torch.int32, device)
        self.temperatures = InputBuffer((seqs,), torch.float32, device) if self.rank == 0 else None
        self.positions = np.arange(config.max_model_len, dtype=np.int64)
        self.block_offsets = np.arange(self.block_size, dtype=np.int32)
        # Rank zero already waits in sampled.tolist(); other ranks need a host reuse fence.
        self.input_copy_done = torch.cuda.Event() if self.rank != 0 else None
        self.input_copy_pending = False

    def prepare_block_tables(self, seqs: list[Sequence]):
        count = len(seqs)
        if count > len(self.tables.array):
            raise ValueError("block table batch exceeds max_num_seqs")
        table = self.tables.array[:count]
        table.fill(-1)
        for i, seq in enumerate(seqs):
            n = len(seq.block_table)
            if n > table.shape[1]:
                raise ValueError("block table exceeds max_model_len")
            table[i, :n] = seq.block_table
        return self.tables.upload(count)

    def dp_vote(self, value, *, require_all=False):
        flag = torch.tensor(int(value), device='cpu')
        dist.all_reduce(flag, op=dist.ReduceOp.MIN if require_all else dist.ReduceOp.MAX)
        return bool(flag.item())

    def run_placeholder(self, is_prefill, release_previous):
        placeholder = self.placeholder
        placeholder.block_table = [self.config.num_kvcache_blocks]
        self.run([placeholder], is_prefill, pre_sampler_sync=release_previous)

    def prepare_prefill(self, seqs: list[Sequence]):
        if len(seqs) > self.config.max_num_seqs:
            raise ValueError("prefill batch exceeds max_num_seqs")
        input_ids = self.input_ids.array
        positions = self.input_positions.array
        cu_seqlens_q = self.lengths.array[:len(seqs) + 1]
        cu_seqlens_k = self.lengths.array[len(seqs) + 1:2 * (len(seqs) + 1)]
        cu_seqlens_q[0] = cu_seqlens_k[0] = 0
        slots = self.slots.array
        token_count = slot_count = 0
        max_seqlen_q = 0
        max_seqlen_k = 0
        block_tables = None
        for row, seq in enumerate(seqs):
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            next_token = token_count + seqlen_q
            if next_token > len(input_ids) or end > len(self.positions):
                raise ValueError("prefill exceeds input buffer capacity")
            input_ids[token_count:next_token] = seq[start:end]
            positions[token_count:next_token] = self.positions[start:end]
            token_count = next_token
            cu_seqlens_q[row + 1] = token_count
            cu_seqlens_k[row + 1] = int(cu_seqlens_k[row]) + seqlen_k
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                count = slot_end - slot_start
                np.add(self.block_offsets[:count], slot_start, out=slots[slot_count:slot_count + count])
                slot_count += count
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        lengths = self.lengths.upload(2 * (len(seqs) + 1))
        q, k = lengths[:len(seqs) + 1], lengths[len(seqs) + 1:]
        set_context(True, q, k, max_seqlen_q, max_seqlen_k, self.slots.upload(slot_count), None, block_tables)
        return self.input_ids.upload(token_count), self.input_positions.upload(token_count)

    def prepare_decode(self, seqs: list[Sequence]):
        count = len(seqs)
        block_tables = self.prepare_block_tables(seqs)
        ids, positions = self.input_ids.array, self.input_positions.array
        slots, lengths = self.slots.array, self.lengths.array
        for row, seq in enumerate(seqs):
            ids[row] = seq.last_token
            lengths[row] = seq.num_tokens
            positions[row] = seq.num_tokens - 1
            slots[row] = seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1
        set_context(False, slot_mapping=self.slots.upload(count), context_lens=self.lengths.upload(count),
                    block_tables=block_tables)
        return self.input_ids.upload(count), self.input_positions.upload(count)

    def prepare_native(self, seqs, is_prefill, *, lookahead=False, buffers=None):
        from nanovllm import _scheduler_native

        count = len(seqs)
        if buffers is None:
            buffers = (self.input_ids, self.input_positions, self.slots, self.lengths, self.tables, self.temperatures)
        input_ids, positions, slot_ids, seq_lengths, block_tables, sample_temps = buffers
        sample = sample_temps.array if self.rank == 0 else None
        tokens, slots, max_q, max_k, has_prefix = _scheduler_native.pack_inputs(
            seqs, is_prefill, input_ids.array, positions.array, slot_ids.array,
            seq_lengths.array, block_tables.array, sample, lookahead)
        slot_mapping = slot_ids.upload(slots)
        if is_prefill:
            lengths = seq_lengths.upload(2 * (count + 1))
            q, k = lengths[:count + 1], lengths[count + 1:]
            tables = block_tables.upload(count) if has_prefix else None
            set_context(True, q, k, max_q, max_k, slot_mapping, None, tables)
        else:
            set_context(False, slot_mapping=slot_mapping, context_lens=seq_lengths.upload(count),
                        block_tables=block_tables.upload(count))
        temperatures = sample_temps.upload(count) if sample is not None else None
        return None if lookahead else input_ids.upload(tokens), positions.upload(tokens), temperatures

    def prepare_sample(self, seqs: list[Sequence]):
        for row, seq in enumerate(seqs):
            self.temperatures.array[row] = seq.temperature
        return self.temperatures.upload(len(seqs))

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def clone_blocks(self, pairs: list[tuple[int, int]]):
        """kv_cache[..., dst] = kv_cache[..., src] for every layer, k and v (clone_and_zero_states_and_blocks, scheduler.hpp:1264)."""
        src, dst = zip(*pairs)
        self.kv_cache[:, :, list(dst)] = self.kv_cache[:, :, list(src)]

    def run_step(self, metadata, is_prefill, pre_sampler_sync):
        # Send only data to workers; the callback owns rank-zero CPU resources.
        seqs = [item.seq for item in metadata]
        if self.world_size > 1:
            self.write_shm("run", seqs, is_prefill)
        return self.run(seqs, is_prefill, pre_sampler_sync=pre_sampler_sync)

    def sample_sequences(self, logits, temperatures, seqs, is_prefill):
        from nanovllm.layers.fused_sample import sample_topk

        def upload(values):
            return torch.tensor(values, dtype=torch.int64, device='cpu', pin_memory=True).to(
                logits.device, non_blocking=True)

        grammar = getattr(self, 'grammar', None)
        if grammar is not None and grammar.matchers:
            grammar.apply_masks(logits, seqs, is_prefill)
        groups = {}
        for row, seq in enumerate(seqs):
            position = seq.num_cached_tokens + seq.num_scheduled_tokens if is_prefill else seq.num_tokens
            mask_eos = not seq.ignore_eos and position - seq.num_prompt_tokens < seq.first_n_token_no_eos
            groups.setdefault((seq.temperature, mask_eos), []).append((row, seq.seed, position))
        output = torch.empty(len(seqs), dtype=torch.long, device=logits.device)
        for (temperature, mask_eos), metadata in groups.items():
            rows, seeds, positions = zip(*metadata)
            signed_seeds = [seed if seed < 2**63 else seed - 2**64 for seed in seeds]
            full = len(rows) == len(seqs)
            index = None if full else upload(rows)
            values = logits if full else logits.index_select(0, index)
            if mask_eos:
                values = values.clone() if full else values
                values[:, self.config.eos] = -torch.inf
            if self.config.sampler_force_topk or temperature == 0:
                tokens, _ = sample_topk(values, upload(signed_seeds),
                                        upload(positions),
                                        top_k=1 if temperature == 0 else self.config.sampler_force_topk,
                                        top_p=self.config.sampler_top_p, temperature=temperature)
            else:
                tokens = self.sampler(values, temperatures if full else temperatures.index_select(0, index))
            if full:
                return tokens
            output.index_copy_(0, index, tokens)
        return output

    def run(self, seqs: list[Sequence], is_prefill: bool, *, pre_sampler_sync=None) -> list[int]:
        t0 = perf_counter()
        if self.input_copy_pending:
            self.input_copy_done.synchronize()
        if getattr(self.config, 'scheduler_backend', 'python') == 'cpp' and seqs and not isinstance(seqs[0], Sequence):
            input_ids, positions, temperatures = self.prepare_native(seqs, is_prefill)
        else:
            input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
            temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        if self.input_copy_done is not None:
            self.input_copy_done.record()
            self.input_copy_pending = True
        ev_forward, ev_sample, ev_end = self.cuda_events
        t1 = perf_counter()
        ev_forward.record()
        logits = self.run_model(input_ids, positions, is_prefill)
        ev_sample.record()
        t2 = perf_counter()
        token_ids = None
        if self.rank == 0:
            sampled = self.sample_sequences(logits, temperatures, seqs, is_prefill)
            ev_end.record()
            if pre_sampler_sync is not None:
                pre_sampler_sync()
            token_ids = sampled.tolist()
            t3 = perf_counter()
            self.last_timing = dict(
                cpu_prepare=t1 - t0,
                cpu_launch=t2 - t1,
                cpu_sample_wait=t3 - t2,
                gpu_forward=ev_forward.elapsed_time(ev_sample) / 1000,
                gpu_sample=ev_sample.elapsed_time(ev_end) / 1000,
            )
        reset_context()
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
