from dataclasses import dataclass
from time import perf_counter

import torch

from nanovllm.engine.input_buffers import InputBuffer
from nanovllm.engine.zos_inputs import build_remap
from nanovllm.utils.context import reset_context
from nanovllm.utils.sync_guard import forbid_cuda_sync


@dataclass(slots=True)
class DecodeState:
    seqs: list
    scheduled_at: float
    schedule_seconds: float
    preempted: list[int]
    recomputed_tokens: int
    prepare_seconds: float = 0.0
    launch_seconds: float = 0.0
    sampled: torch.Tensor | None = None
    result: torch.Tensor | None = None
    events: tuple | None = None


class OverlapRunner:
    def __init__(self, runner):
        self.runner = runner
        self.slot = 0
        names = ('input_ids', 'input_positions', 'slots', 'lengths', 'tables', 'temperatures')
        original = [getattr(runner, name) for name in names]
        self.inputs = [tuple(InputBuffer(buffer.array.shape, buffer.device.dtype, buffer.device.device)
                             for buffer in original) for _ in range(2)]
        self.output_buffers = [torch.empty(runner.config.max_num_seqs, dtype=torch.int64,
                                           device='cpu', pin_memory=True) for _ in range(2)]
        device = runner.input_ids.device.device
        self.remap = [InputBuffer((runner.config.max_num_seqs,), torch.int64, device) for _ in range(2)]
        self.events = [tuple(torch.cuda.Event(enable_timing=True) for _ in range(3)) for _ in range(2)]

    def forward(self, state, previous):
        runner = self.runner
        start = perf_counter()
        with torch.compiler.set_stance("eager_on_recompile"), forbid_cuda_sync():
            ids, positions, temperatures = runner.prepare_native(
                state.seqs, False, lookahead=previous is not None, buffers=self.inputs[self.slot])
            if previous is not None:
                if state.seqs == previous.seqs:
                    ids = previous.sampled
                else:
                    rows = build_remap((seq.seq_id for seq in previous.seqs), (seq.seq_id for seq in state.seqs))
                    remap = self.remap[self.slot]
                    remap.array[:len(rows)] = rows
                    ids = previous.sampled.index_select(0, remap.upload(len(rows)))
            prepared = perf_counter()
            self.events[self.slot][0].record()
            logits = runner.run_model(ids, positions, False)
            self.events[self.slot][1].record()
        state.prepare_seconds = prepared - start
        state.launch_seconds = perf_counter() - prepared
        return logits, temperatures

    def sample(self, state, logits, temperatures):
        with torch.compiler.set_stance("eager_on_recompile"), forbid_cuda_sync():
            state.sampled = self.runner.sample_sequences(logits, temperatures, state.seqs, False)
            state.result = self.output_buffers[self.slot][:len(state.seqs)]
            state.result.copy_(state.sampled, non_blocking=True)
            state.events = self.events[self.slot]
            state.events[2].record()
        self.slot ^= 1
        reset_context()

    def finish(self, state):
        started = perf_counter()
        forward, sample, done = state.events
        done.synchronize()
        wait = perf_counter() - started
        return state.result.tolist(), dict(cpu_prepare=state.prepare_seconds, cpu_launch=state.launch_seconds,
                                           cpu_sample_wait=wait, gpu_forward=forward.elapsed_time(sample) / 1000,
                                           gpu_sample=sample.elapsed_time(done) / 1000)
