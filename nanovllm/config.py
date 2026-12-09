import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    prefill_attempt_interval: int = 70  # try prefill once every this many decode steps (scheduler.hpp:308)
    prefill_watermark: float = 0.9      # and only while KV block usage is at most this (scheduler.hpp:80)
    stop_preempted_request: bool = False  # a preempted request ends as FINISHED_PREEMPTED instead of being recomputed (scheduler.hpp:771)

    scheduler_backend: str = 'python'
    zero_overhead_scheduling: bool = False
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
        if self.speculative_adaptive and self.draft_model is None:
            raise ValueError('adaptive speculation requires a draft model')
        if self.draft_model is not None:
            if self.scheduler_backend != 'cpp' or self.tensor_parallel_size != 1 or self.zero_overhead_scheduling:
                raise ValueError('speculative decoding currently requires synchronous C++ scheduling and TP=1')
            if not 1 <= self.speculative_depth <= 32:
                raise ValueError('speculative_depth must be in [1, 32]')
        assert self.gc_interval_step >= 0
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
