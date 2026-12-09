from collections import deque
from time import perf_counter

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import AllocStatus, BlockManager
from nanovllm.sampling_params import SamplingParams


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.max_model_len = config.max_model_len
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.prompted: deque[Sequence] = deque()  # KV already computed (forked), waiting to enter running (scheduler.hpp:1125)
        self.finished: list[Sequence] = []  # left the queues in a FINISHED_* state; blocks not yet freed
        self.preempted: list[int] = []
        self.clone_pairs: list[tuple[int, int]] = []  # (src, dst) KV blocks to copy before this step runs; taken by LLMEngine.step
        self.recomputed_tokens = 0  # num_tokens of the seqs preempted since the last step (KV thrown away); reset by LLMEngine.step
        self.prefill_attempt_interval = config.prefill_attempt_interval
        self.prefill_watermark = config.prefill_watermark
        self.dp_vote = None
        self.vote_us = 0.
        self.prefill_any_attempt_interval = getattr(config, 'prefill_any_attempt_interval', 100)
        self.stop_preempted_request = config.stop_preempted_request
        self.fork_pairs = []
        self._fork_seed_offset = 0
        self.decode_step = 0  # decode steps since the last prefill step (scheduler.hpp:677)

    def is_finished(self):
        return not self.waiting and not self.running and not self.prompted

    def add(self, seq: Sequence):
        if seq.num_prompt_tokens > self.max_model_len - 1:
            seq.status = SequenceStatus.FINISHED_IGNORED
        self.waiting.append(seq)

    def abort(self, seq_ids: list[int]):
        """Only marks. Queues and blocks are cleaned up by the next schedule() / step() (scheduler.hpp:144)."""
        ids = set(seq_ids)
        for seq in [*self.waiting, *self.running, *self.prompted]:
            if seq.seq_id in ids and not seq.is_finished:
                seq.status = SequenceStatus.FINISHED_ABORTED

    def _want_prefill(self) -> bool:
        """Whether this step should try prefill (scheduler.hpp:308-313). 5.3 wraps a DP vote around it."""
        if not self.waiting:
            return False
        if not self.running:
            return True
        if self.decode_step % self.prefill_attempt_interval:
            return False
        bm = self.block_manager
        return 1 - len(bm.free_block_ids) / len(bm.blocks) <= self.prefill_watermark

    def _prefill(self) -> list[Sequence]:
        scheduled_seqs = []
        num_batched_tokens = 0
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                status, num_cached_blocks = self.block_manager.can_allocate(seq)
                if status == AllocStatus.NEVER:
                    seq.status = SequenceStatus.FINISHED_IGNORED
                    self.finished.append(self.waiting.popleft())
                    continue
                if status == AllocStatus.LATER:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)
            if seq.num_scheduled_tokens < num_tokens:
                break
        return scheduled_seqs

    def _decode(self) -> list[Sequence]:
        # Check the whole candidate batch before mutating any KV state. Only the
        # pressure path needs the shortest-first / longest-victim ordering.
        if len(self.running) <= self.max_num_seqs:
            bm = self.block_manager
            free = len(bm.free_block_ids)
            if sum(len(seq) % self.block_size == 1 for seq in self.running) <= free:
                scheduled = list(self.running)
                for seq in scheduled:
                    seq.num_scheduled_tokens = 1
                    seq.is_prefill = False
                    bm.may_append(seq)
                return scheduled
        return self._decode_with_pressure()

    def _decode_with_pressure(self) -> list[Sequence]:
        running = sorted(self.running, key=lambda seq: seq.num_completion_tokens, reverse=True)
        scheduled = []
        l, r = 0, len(running)
        while l < r and len(scheduled) < self.max_num_seqs:
            seq = running[r-1]
            while not self.block_manager.can_append(seq) and r - l > 1:
                self.preempt(running[l])
                l += 1
            if self.block_manager.can_append(seq):
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled.append(seq)
            else:
                self.preempt(seq)
            r -= 1
        assert scheduled
        self.running = deque(running[l:r]+scheduled)
        return scheduled

    def schedule(self) -> tuple[list[Sequence], bool]:
        for queue in (self.running, self.waiting, self.prompted):
            for _ in range(len(queue)):
                seq = queue[0]
                if seq.is_finished:
                    self.finished.append(queue.popleft())
                else:
                    queue.rotate(-1)

        if self.dp_vote is not None:
            return self._schedule_dp()
        if self._want_prefill():
            seqs = self._prefill()
            if seqs:
                self.decode_step = 0
                return seqs, True

        self._admit_prompted()
        if not self.running:
            return [], True
        seqs = self._decode()
        self.decode_step += 1
        return seqs, False

    def _schedule_dp(self):
        from nanovllm.engine.parallel_groups import prefill_vote_kind

        self.vote_us = 0.

        def vote(value, *, require_all=False):
            start = perf_counter()
            result = self.dp_vote(value, require_all=require_all)
            self.vote_us += (perf_counter() - start) * 1e6
            return result

        kind = prefill_vote_kind(self.decode_step, self.prefill_attempt_interval, self.prefill_any_attempt_interval)
        if kind is not None:
            bm = self.block_manager
            want = bool(self.waiting) and (not self.running or
                   1 - len(bm.free_block_ids) / len(bm.blocks) <= self.prefill_watermark)
            if vote(want, require_all=kind == 'all'):
                seqs = self._prefill() if want else []
                if vote(bool(seqs)):
                    self.decode_step = 0
                    return seqs, True
        self._admit_prompted()
        self.decode_step += 1
        return self._decode() if self.running else [], False

    def fork(self, parent: Sequence) -> Sequence:
        """A child that shares parent's computed prompt KV, queued in prompted (scheduler.hpp:1061-1120)."""
        self._fork_seed_offset += 1
        child = Sequence(
            parent.prompt_token_ids,
            SamplingParams(
                temperature=parent.temperature,
                max_tokens=parent.max_tokens,
                ignore_eos=parent.ignore_eos,
                seed=(parent.seed + self._fork_seed_offset) % (2**64),
                first_n_token_no_eos=parent.first_n_token_no_eos
            )
        )
        child.structured = parent.structured
        if child.structured:
            self.fork_pairs.append((parent.seq_id, child.seq_id))
        child.arrival_time = parent.arrival_time
        child.block_table = parent.block_table[:]
        child.num_cached_tokens = min(parent.num_cached_tokens, child.num_tokens - 1)
        self.block_manager.pin(child.block_table)
        self.prompted.append(child)
        return child

    def _admit_prompted(self):
        """prompted -> running; copy-on-write the last block of each forked seq (scheduler.hpp:595-619)."""
        while self.prompted and len(self.running) < self.max_num_seqs:
            seq = self.prompted[0]
            if not self.block_manager.free_block_ids:
                break
            num_blocks = (seq.num_cached_tokens + self.block_size - 1) // self.block_size
            src, dst = seq.block_table[num_blocks - 1], self.block_manager._allocate_block()
            self.clone_pairs.append((src, dst))
            self.block_manager.unpin([src] + seq.block_table[num_blocks:])
            seq.block_table[num_blocks-1] = dst
            del seq.block_table[num_blocks:]
            seq.status = SequenceStatus.RUNNING
            self.running.append(self.prompted.popleft())

    def preempt(self, seq: Sequence):
        self.preempted.append(seq.seq_id)
        self.recomputed_tokens += seq.num_tokens
        seq.num_preemptions += 1
        self.block_manager.deallocate(seq)
        if self.stop_preempted_request or seq.structured:
            seq.status = SequenceStatus.FINISHED_PREEMPTED
            self.finished.append(seq)
            return
        seq.reset_for_recompute()
        seq.status = SequenceStatus.WAITING
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            if seq.is_finished:
                continue
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            if is_prefill and seq.n > 1 and seq.num_completion_tokens == 1:
                for _ in range(seq.n-1):
                    self.fork(seq)
            if not seq.ignore_eos and token_id == self.eos and seq.num_completion_tokens > seq.first_n_token_no_eos:
                seq.status = SequenceStatus.FINISHED_STOPPED
            elif seq.num_completion_tokens == seq.max_tokens or seq.num_tokens >= self.max_model_len:
                seq.status = SequenceStatus.FINISHED_LENGTH_CAPPED
