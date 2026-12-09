from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import dataclass
from time import perf_counter
from types import SimpleNamespace

import torch


@dataclass(slots=True)
class PendingGrammar:
    seq: object
    future: object
    deadline: float


class GrammarRequests:
    """Compile outside the engine loop, then own one matcher per admitted sequence."""

    def __init__(self, tokenizer, vocab_size, device, eos):
        self.tokenizer = tokenizer
        self.vocab_size = vocab_size
        self.eos = eos
        self.compiler = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='grammar')
        self.stream = torch.cuda.Stream(device=device)
        self.pending = {}
        self.matchers = {}
        self.failed = []

    def submit(self, seq, schema, timeout):
        deadline = perf_counter() + timeout
        future = self.pool.submit(self._compile, schema)
        self.pending[seq.seq_id] = PendingGrammar(seq, future, deadline)

    def _compile(self, schema):
        if self.compiler is None:
            import xgrammar as xgr

            info = xgr.TokenizerInfo.from_huggingface(
                self.tokenizer, vocab_size=self.vocab_size, stop_token_ids=[self.eos])
            self.compiler = xgr.GrammarCompiler(info, max_threads=2, cache_enabled=True)
            self.xgr = xgr
        compiled = self.compiler.compile_json_schema(schema, any_whitespace=True, max_whitespace_cnt=1)
        return compiled, perf_counter()

    def pump(self, admit, *, idle):
        if idle and self.pending:
            timeout = min(item.deadline for item in self.pending.values()) - perf_counter()
            wait([item.future for item in self.pending.values()], timeout=max(0., timeout), return_when=FIRST_COMPLETED)
        now = perf_counter()
        for seq_id, item in list(self.pending.items()):
            if not item.future.done() and now < item.deadline:
                continue
            del self.pending[seq_id]
            try:
                compiled, completed_at = item.future.result(timeout=0)
                if completed_at > item.deadline:
                    raise TimeoutError
                matcher = self.xgr.GrammarMatcher(compiled)
            except Exception:
                item.future.cancel()
                self._fail(item.seq, 'xgrammar runtime errors or timeout')
                continue
            admit(item.seq)
            self.matchers[seq_id] = (compiled, matcher, 0)

    def abort(self, ids):
        for seq_id in ids:
            item = self.pending.pop(seq_id, None)
            if item is not None:
                item.future.cancel()
                self._fail(item.seq, 'abort')

    def _fail(self, seq, reason):
        self.failed.append(SimpleNamespace(seq_id=seq.seq_id, num_prompt_tokens=seq.num_prompt_tokens,
                           num_completion_tokens=0, arrival_time=seq.arrival_time, token_times=[],
                           num_preemptions=0, finish_reason=reason, completion_token_ids=[]))

    def fork(self, parent, child):
        compiled, _, _ = self.matchers[parent]
        self.matchers[child] = (compiled, self.xgr.GrammarMatcher(compiled), 0)

    def finish(self, seq_id):
        self.matchers.pop(seq_id, None)

    @torch.inference_mode()
    def apply_masks(self, logits, seqs, is_prefill):
        rows = []
        for row, seq in enumerate(seqs):
            state = self.matchers.get(seq.seq_id)
            if state is None or seq.is_finished:
                continue
            if is_prefill and seq.num_cached_tokens + seq.num_scheduled_tokens < seq.num_tokens:
                continue
            rows.append((row, self.advance_committed(seq, state)))
        self._apply_rows(logits, rows)

    def advance_committed(self, seq, state):
        compiled, matcher, consumed = state
        tokens = seq.completion_token_ids
        for token in tokens[consumed:]:
            if not matcher.accept_token(token):
                raise RuntimeError(f'grammar rejected a committed token for request {seq.seq_id}')
        self.matchers[seq.seq_id] = (compiled, matcher, len(tokens))
        return matcher

    @torch.inference_mode()
    def apply_speculative_masks(self, logits, seqs, proposals, depths):
        if not self.matchers:
            return
        proposed = proposals.tolist()
        rows = []
        offset = 0
        for seq, tokens, depth in zip(seqs, proposed, depths):
            state = self.matchers.get(seq.seq_id)
            if state is not None:
                trial = self.advance_committed(seq, state).fork()
                rows.append((offset, trial.fork()))
                for i, token in enumerate(tokens[:depth], start=1):
                    if not trial.accept_token(token) or trial.is_terminated():
                        break
                    rows.append((offset + i, trial.fork()))
            offset += depth + 1
        self._apply_rows(logits, rows)

    def _apply_rows(self, logits, rows):
        if not rows:
            return
        masks = self.xgr.allocate_token_bitmask(len(rows), self.vocab_size).pin_memory()
        for index, (_, matcher) in enumerate(rows):
            matcher.fill_next_token_bitmask(masks, index)
        indices = torch.tensor([row for row, _ in rows], dtype=torch.long, device='cpu', pin_memory=True)
        with torch.cuda.stream(self.stream):
            masks = masks.to(logits.device, non_blocking=True)
            indices = indices.to(logits.device, non_blocking=True)
        consumer = torch.cuda.current_stream(logits.device)
        consumer.wait_stream(self.stream)
        masks.record_stream(consumer)
        indices.record_stream(consumer)
        selected = logits.index_select(0, indices).float()
        self.xgr.apply_token_bitmask_inplace(selected, masks, backend='triton')
        logits.index_copy_(0, indices, selected.to(logits.dtype))

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
