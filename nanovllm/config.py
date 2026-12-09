import os
import json
from types import SimpleNamespace

import torch
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    mla_cache: str = 'latent'
    moe_backend: str = 'grouped'
    fp8_attn: bool = False
    fp8_mlp: bool = False
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    expert_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    prefill_attempt_interval: int = 70  # try prefill once every this many decode steps (scheduler.hpp:308)
    prefill_any_attempt_interval: int = 100
    prefill_watermark: float = 0.9      # and only while KV block usage is at most this (scheduler.hpp:80)
    stop_preempted_request: bool = False  # a preempted request ends as FINISHED_PREEMPTED instead of being recomputed (scheduler.hpp:771)

    scheduler_backend: str = 'python'
    zero_overhead_scheduling: bool = False
    batch_invariant: bool = False
    sampler_force_topk: int = 0
    sampler_top_p: float = 1.0
    draft_model: str | None = None
    speculative_depth: int = 3
    speculative_adaptive: bool = False
    speculative_curve_cache: str | None = None
    gc_interval_step: int = 1000  # 0 leaves GC policy unchanged

    def __post_init__(self):
        if self.scheduler_backend not in ('python', 'cpp'):
            raise ValueError('scheduler_backend must be python or cpp')
        if self.zero_overhead_scheduling and (self.scheduler_backend != 'cpp' or self.tensor_parallel_size != 1):
            raise ValueError('overlapped scheduling requires the C++ scheduler and TP=1')
        if not 0 <= self.sampler_force_topk <= 4096 or not 0 < self.sampler_top_p <= 1:
            raise ValueError('invalid sampler top-K or top-p')
        if self.sampler_top_p < 1 and not self.sampler_force_topk:
            raise ValueError('nucleus sampling requires sampler_force_topk')
        if self.batch_invariant and self.speculative_adaptive:
            raise ValueError('batch-invariant verification requires a fixed draft depth')
        if self.speculative_adaptive and self.draft_model is None:
            raise ValueError('adaptive speculation requires a draft model')
        if self.draft_model is not None:
            if self.scheduler_backend != 'cpp' or self.tensor_parallel_size != 1:
                raise ValueError('speculative decoding currently requires C++ scheduling and TP=1')
            if not 1 <= self.speculative_depth <= 32:
                raise ValueError('speculative_depth must be in [1, 32]')
        assert self.gc_interval_step >= 0
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        with open(os.path.join(self.model, 'config.json'), encoding='utf-8') as f:
            raw = json.load(f)
        if self.expert_parallel_size != 1:
            if self.scheduler_backend != 'python' or min(self.prefill_attempt_interval, self.prefill_any_attempt_interval) < 1:
                raise ValueError('eager EP requires the Python scheduler and positive vote intervals')
            if (raw.get('model_type') != 'deepseek_v2' or self.moe_backend != 'grouped'
                    or self.mla_cache != 'latent' or self.fp8_attn or self.fp8_mlp
                    or not 2 <= self.expert_parallel_size <= 8
                    or raw['n_routed_experts'] % self.expert_parallel_size):
                raise ValueError('EP requires evenly sharded V2-Lite BF16 latent/grouped experts')
        if raw.get('model_type') == 'deepseek_v2':
            if (self.tensor_parallel_size != 1 or not self.enforce_eager or self.zero_overhead_scheduling
                    or self.draft_model or self.batch_invariant):
                raise ValueError('DeepSeek-V2-Lite requires eager execution and TP=1')
            raw['dtype'] = getattr(torch, raw.get('torch_dtype', 'bfloat16'))
            self.hf_config = SimpleNamespace(**raw)
        else:
            self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
