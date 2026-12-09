from itertools import accumulate
from pathlib import Path
from statistics import median
from time import perf_counter
from weakref import proxy

import torch

from nanovllm.engine.draft_budget import RuntimeCurve, allocate_on_device, choose_budget, load_curve, save_curve
from nanovllm.layers.verify_triton import verify_compact
from nanovllm.models.eagle3 import Eagle3
from nanovllm.utils.context import get_context, reset_context, set_context


class SpeculativeRunner:
    def __init__(self, runner, path, depth):
        self.runner = proxy(runner)
        self.depth = depth
        self.curve_cache_hit = False
        self.device = torch.device('cuda', runner.rank)
        self.block_size = runner.block_size
        self.width = (runner.config.max_model_len + self.block_size - 1) // self.block_size
        capacity = runner.config.max_num_seqs
        self.available = list(reversed(range(capacity)))
        self.states = {}
        self.history = {}
        self.curve = None
        self.draft = Eagle3.load(path, device=self.device)
        model = runner.model
        if self.draft.hidden_size != model.lm_head.weight.shape[1]:
            raise ValueError('draft checkpoint must match the target hidden size')
        self.draft.set_cache(torch.empty((2, capacity * self.width, self.block_size,
                                         self.draft.kv_heads, self.draft.head_dim), device=self.device,
                                        dtype=model.lm_head.weight.dtype))
        vocab = model.lm_head.weight.shape[0]
        ids = torch.arange(self.draft.d2t.numel(), device=self.device)
        target_ids = self.draft.target_token_ids(ids)
        if bool(((target_ids < 0) | (target_ids >= vocab)).any()):
            raise ValueError('draft checkpoint has an incompatible vocabulary')
        self.inverse = torch.full((vocab,), -1, dtype=torch.int32, device=self.device)
        self.inverse[target_ids] = ids.int()
        count = len(model.model.layers)
        self.feature_layers = (2, count // 2, count - 3)
        self.target_graph = None
        if not runner.enforce_eager:
            from nanovllm.engine.speculative_graph import VerificationGraph

            self.target_graph = VerificationGraph(runner, self.feature_layers, self.device)
        self.refresh_overlap = runner.config.zero_overhead_scheduling
        self.overlapped_refreshes = 0
        self.pipelined_rounds = 0
        if self.refresh_overlap:
            self.host_result = torch.empty((2, capacity, depth + 2), dtype=torch.long, device='cpu', pin_memory=True)
            self.result_ready = [torch.cuda.Event(), torch.cuda.Event()]
        self.seed = 0
        self.verify_events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(3))

    @torch.inference_mode()
    def profile_budget(self):
        cap = self.runner.config.max_num_seqs * (self.depth + 1)
        buckets = sorted({1, cap, *(2**i for i in range(cap.bit_length()) if 2**i < cap)})
        cache = self.runner.config.speculative_curve_cache
        if cache is not None:
            cache = Path(cache).expanduser()
            config = self.runner.config
            files = sorted(Path(config.model).glob('*.safetensors'))
            key = dict(version=1, model=str(Path(config.model).resolve()),
                       weights=[[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in files],
                       gpu=torch.cuda.get_device_name(self.device), torch=str(torch.__version__),
                       dtype=str(self.runner.model.lm_head.weight.dtype), depth=self.depth,
                       max_model_len=config.max_model_len, buckets=buckets)
            self.curve = load_curve(cache, key)
            self.curve_cache_hit = self.curve is not None
            if self.curve_cache_hit:
                return
        samples = []
        for total in buckets:
            queries = [self.depth + 1] * (total // (self.depth + 1))
            if remainder := total % (self.depth + 1):
                queries.append(remainder)
            positions = self.context([0] * len(queries), queries)
            ids = torch.zeros(total, device=self.device, dtype=torch.long)
            durations = []
            try:
                for _ in range(4):
                    start, end = self.verify_events[:2]
                    start.record()
                    hidden, _ = self.runner.model.model(ids, positions, self.feature_layers)
                    self.runner.model.lm_head.project(hidden)
                    end.record()
                    end.synchronize()
                    durations.append(start.elapsed_time(end) / 1000)
            finally:
                reset_context()
            samples.append(median(durations[1:]))
        self.curve = RuntimeCurve(tuple(buckets), tuple(samples))
        if cache is not None:
            save_curve(cache, key, self.curve)

    def plan(self, batch):
        if self.curve is None:
            return [self.depth] * len(batch)
        history = [self.history.get(seq.seq_id, [0.55] * self.depth) for seq in batch]
        budget = choose_budget(history, self.curve)
        if budget == 0:
            return [0] * len(batch)
        return allocate_on_device(self.tensor(history, torch.float32), budget).tolist()

    def finish(self, seq_ids):
        self.forget(seq_ids)
        for seq_id in seq_ids:
            self.history.pop(seq_id, None)

    def forget(self, seq_ids):
        for seq_id in seq_ids:
            state = self.states.pop(seq_id, None)
            if state is not None:
                self.available.append(state[0])

    def tensor(self, values, dtype=torch.long):
        if self.refresh_overlap:
            return torch.tensor(values, dtype=dtype, device='cpu', pin_memory=True).to(self.device, non_blocking=True)
        return torch.tensor(values, dtype=dtype, device=self.device)

    def context(self, starts, lengths, tables=None):
        if isinstance(starts, torch.Tensor):
            rows = self.tensor([i for i, length in enumerate(lengths) for _ in range(length)])
            columns = self.tensor([i for length in lengths for i in range(length)])
            positions = starts[rows] + columns
            width = max(map(len, tables))
            blocks = self.tensor([table + [-1] * (width - len(table)) for table in tables], torch.int32)
            slots = blocks[rows, positions // self.block_size] * self.block_size + positions % self.block_size
            ends = starts + self.tensor(lengths)
            zero = torch.zeros(1, device=self.device, dtype=torch.int32)
            cu_k = torch.cat((zero, ends.cumsum(0, dtype=torch.int32)))
            set_context(True, self.tensor([0, *accumulate(lengths)], torch.int32), cu_k,
                        max(lengths), self.runner.config.max_model_len, slots.int(), block_tables=blocks)
            return positions
        ends = [a + b for a, b in zip(starts, lengths)]
        positions = [i for a, b in zip(starts, ends) for i in range(a, b)]
        slots = [-1] * len(positions)
        blocks = None
        if tables is not None:
            slots = [table[i // self.block_size] * self.block_size + i % self.block_size
                     for table, start, end in zip(tables, starts, ends) for i in range(start, end)]
            width = max(map(len, tables))
            blocks = self.tensor([table + [-1] * (width - len(table)) for table in tables], torch.int32)
        set_context(True, self.tensor([0, *accumulate(lengths)], torch.int32),
                    self.tensor([0, *accumulate(ends)], torch.int32), max(lengths), max(ends),
                    self.tensor(slots, torch.int32), block_tables=blocks)
        return self.tensor(positions)

    def draft_forward(self, tokens, features, rows, starts, lengths):
        tables = [list(range(slot * self.width, (slot + 1) * self.width)) for slot in rows]
        positions = self.context(starts, lengths, tables)
        try:
            return self.draft(tokens, positions, features)
        finally:
            reset_context()

    def initialize_rows(self, batch):
        missing = [seq for seq in batch if seq.seq_id not in self.states]
        if not missing:
            return
        if len(missing) > len(self.available):
            scheduled_ids = {seq.seq_id for seq in batch}
            self.forget([seq_id for seq_id in self.states if seq_id not in scheduled_ids])
        prefixes = [seq[:-1] for seq in missing]
        lengths = list(map(len, prefixes))
        starts = [0] * len(missing)
        positions = self.context(starts, lengths)
        try:
            _, features = self.runner.model.model(self.tensor([t for p in prefixes for t in p]), positions,
                                                   self.feature_layers)
        finally:
            reset_context()
        rows = [self.available.pop() for _ in missing]
        shifted = self.tensor([t for seq, prefix in zip(missing, prefixes) for t in (*prefix[1:], seq.last_token)])
        logits, hidden = self.draft_forward(shifted, features, rows, starts, lengths)
        for seq, row, tail in zip(missing, rows, accumulate(lengths)):
            self.states[seq.seq_id] = row, logits[tail - 1].clone(), hidden[tail - 1].clone()

    @staticmethod
    def probabilities(logits, temperatures, *, top_k=0, top_p=1.0):
        greedy = logits.argmax(dim=-1, keepdim=True)
        values = logits.float()
        scaled = (values - values.amax(dim=-1, keepdim=True)) / temperatures.clamp_min(torch.finfo(values.dtype).tiny)
        if top_k:
            values, ids = scaled.topk(min(top_k, logits.shape[-1]), dim=-1, sorted=True)
            weights = values.softmax(dim=-1)
            if top_p < 1:
                weights = weights.masked_fill(weights.cumsum(dim=-1) - weights >= top_p, 0.)
                weights = weights / weights.sum(dim=-1, keepdim=True)
            probs = torch.zeros_like(scaled).scatter_(-1, ids, weights)
        else:
            probs = scaled.softmax(dim=-1)
        one_hot = torch.zeros_like(probs).scatter_(-1, greedy, 1.)
        return torch.where(temperatures == 0, one_hot, probs)

    @torch.inference_mode()
    def verify(self, batch, depths, *, previous=None, defer=False):
        started = perf_counter()
        self.initialize_rows(batch)
        rows, logits, hidden = zip(*(self.states[s.seq_id] for s in batch))
        logits, hidden = torch.stack(logits), torch.stack(hidden)
        starts = [s.num_cached_tokens for s in batch]
        last = self.tensor([s.last_token for s in batch])
        if previous is not None:
            _, _, _, prior_tokens, prior_accepted, _ = previous
            starts = self.tensor(starts) + prior_accepted + 1
            last = prior_tokens.gather(1, prior_accepted.long()[:, None]).squeeze(1)
        temps = self.tensor([s.temperature for s in batch], torch.float32)[:, None]
        proposals, draft_probs = [], []
        width = max(depths)
        active = list(range(len(batch)))
        for step in range(width):
            keep = [i for i, row in enumerate(active) if depths[row] > step]
            take = self.tensor(keep)
            active = [active[i] for i in keep]
            logits, hidden = logits[take], hidden[take]
            ids = self.tensor(active)
            q = self.probabilities(logits, temps[ids])
            token = self.draft.target_token_ids((q / torch.empty_like(q).exponential_().clamp_min_(1e-20)).argmax(-1))
            proposals.append(torch.zeros(len(batch), device=self.device, dtype=torch.long).index_copy_(0, ids, token))
            draft_probs.append(torch.zeros((len(batch), q.shape[1]), device=self.device, dtype=q.dtype).index_copy_(0, ids, q))
            if step + 1 < width:
                keep = [i for i, row in enumerate(active) if depths[row] > step + 1]
                take = self.tensor(keep)
                active = [active[i] for i in keep]
                logits, hidden = self.draft_forward(token[take], hidden[take], [rows[i] for i in active],
                                                    starts[self.tensor(active)] + step if previous is not None else [starts[i] + step for i in active], [1] * len(active))
        proposal = torch.stack(proposals, dim=1)
        query = torch.cat((last[:, None], proposal), dim=1)
        lengths = [d + 1 for d in depths]
        flat_rows = self.tensor([i for i, length in enumerate(lengths) for _ in range(length)])
        flat_cols = self.tensor([i for length in lengths for i in range(length)])
        positions = self.context(starts, lengths, [s.block_table for s in batch])
        query_ids = query[flat_rows, flat_cols]
        begin, forward_end, verify_end = (tuple(torch.cuda.Event(enable_timing=True) for _ in range(3))
                                           if defer else self.verify_events)
        prepared = perf_counter()
        begin.record()
        try:
            if self.target_graph is None:
                hidden, features = self.runner.model.model(query_ids, positions, self.feature_layers)
            else:
                hidden, features = self.target_graph.forward(
                    query_ids, positions, get_context(), lengths)
            logits = self.runner.model.lm_head.project(hidden)
        finally:
            reset_context()
        forward_end.record()
        launched = perf_counter()
        grammar = getattr(self.runner, 'grammar', None)
        if grammar is not None:
            grammar.apply_speculative_masks(logits, batch, proposal, depths)
        config = self.runner.config
        eos_rows = [i for i, (seq, position) in enumerate(
            (seq, position) for seq, length in zip(batch, lengths) for position in range(length)
        ) if not seq.ignore_eos and seq.num_completion_tokens + position < seq.first_n_token_no_eos]
        if eos_rows:
            logits[self.tensor(eos_rows), config.eos] = -torch.inf
        flat_probs = self.probabilities(logits, temps[flat_rows],
                                       top_k=config.sampler_force_topk, top_p=config.sampler_top_p)
        probs = torch.empty((len(batch), width + 1, logits.shape[-1]), device=self.device, dtype=torch.float32)
        probs[flat_rows, flat_cols] = flat_probs
        self.seed += 1
        tokens, accepted = verify_compact(probs, torch.stack(draft_probs, dim=1), proposal, self.inverse,
                                          torch.rand(proposal.shape, device=self.device), self.tensor(depths, torch.int32),
                                          seed=self.seed)
        packed = torch.cat((tokens, accepted[:, None]), dim=1)
        verify_end.record()
        if self.refresh_overlap:
            index = int(previous is not None)
            host = self.host_result[index, :packed.size(0), :packed.size(1)]
            host.copy_(packed, non_blocking=True)
            self.result_ready[index].record()
            self.refresh_on_device(batch, rows, starts, lengths, tokens, accepted, features)
            if defer:
                return host, self.result_ready[index], (begin, forward_end, verify_end), tokens, accepted, (prepared, started, launched)
            self.result_ready[index].synchronize()
            packed = host.tolist()
        else:
            packed = packed.tolist()
        timing = self.timing((begin, forward_end, verify_end), (prepared, started, launched))
        return self.finish_verification(batch, depths, packed, timing), features, lengths

    def timing(self, events, times):
        begin, forward_end, verify_end = events
        prepared, started, launched = times
        return dict(cpu_prepare=prepared-started, cpu_launch=launched-prepared,
                                cpu_sample_wait=perf_counter()-launched,
                                gpu_forward=begin.elapsed_time(forward_end)/1000,
                                gpu_sample=forward_end.elapsed_time(verify_end)/1000)

    def finish_verification(self, batch, depths, packed, timing):
        self.last_timing = timing
        if self.curve is not None:
            for seq, depth, row in zip(batch, depths, packed):
                accepted = row[-1]
                rates = self.history.setdefault(seq.seq_id, [0.55] * self.depth)
                for position in range(min(depth, accepted + 1)):
                    rates[position] = 0.85 * rates[position] + 0.15 * (position < accepted)
        return [row[:row[-1] + 1] for row in packed]

    def refresh_on_device(self, batch, slots, starts, lengths, tokens, accepted, features):
        """Enqueue draft repair from GPU acceptance counts before host commit."""
        count = len(batch)
        width = tokens.size(1)
        columns = torch.arange(width, device=self.device)
        kept = accepted.to(torch.long) + 1
        live = columns[None, :] < kept[:, None]
        starts_gpu = starts if isinstance(starts, torch.Tensor) else self.tensor(starts)
        draft_slots, query_starts = self.tensor([slots, [0, *accumulate(lengths[:-1])]]).unbind(0)
        positions = starts_gpu[:, None] + columns
        slot_map = draft_slots[:, None] * (self.width * self.block_size) + positions
        slot_map = slot_map.masked_fill(~live, -1).int().flatten()
        positions = positions.masked_fill(~live, 0).flatten()
        ids = tokens.masked_fill(~live, 0).flatten()
        feature_rows = query_starts[:, None] + torch.minimum(columns, kept[:, None] - 1)
        inputs = features.index_select(0, feature_rows.flatten())

        # Each row has a real sequence followed by an isolated padding sequence.
        # The padding reads scratch metadata and has no KV writes.
        q_lengths = torch.stack((kept, width - kept), dim=1).flatten()
        k_lengths = torch.stack((starts_gpu + kept, width - kept), dim=1).flatten()
        zero = torch.zeros(1, device=self.device, dtype=torch.int32)
        cu_q = torch.cat((zero, q_lengths.cumsum(0, dtype=torch.int32)))
        cu_k = torch.cat((zero, k_lengths.cumsum(0, dtype=torch.int32)))
        pages = draft_slots.int()[:, None] * self.width
        pages = pages + torch.arange(self.width, device=self.device, dtype=torch.int32)
        tables = torch.stack((pages, torch.zeros_like(pages)), dim=1).flatten(0, 1)
        max_k = self.runner.config.max_model_len
        set_context(True, cu_q, cu_k, width, max_k, slot_map, block_tables=tables)
        try:
            logits, hidden = self.draft(ids, positions, inputs)
        finally:
            reset_context()
        tails = torch.arange(count, device=self.device) * width + kept - 1
        logits, hidden = logits[tails], hidden[tails]
        for i, (seq, slot) in enumerate(zip(batch, slots)):
            self.states[seq.seq_id] = slot, logits[i], hidden[i]
        self.overlapped_refreshes += 1

    @torch.inference_mode()
    def refresh(self, batch, tokens, features, lengths):
        rows, starts, sizes, inputs, indices = [], [], [], [], []
        offset = 0
        live_ids = []
        for seq, result, length in zip(batch, tokens, lengths):
            if not seq.is_finished:
                rows.append(self.states[seq.seq_id][0])
                starts.append(seq.num_cached_tokens - len(result))
                sizes.append(len(result))
                inputs.extend(result)
                indices.extend(range(offset, offset + len(result)))
                live_ids.append(seq.seq_id)
            offset += length
        if rows:
            logits, hidden = self.draft_forward(self.tensor(inputs), features[self.tensor(indices)], rows, starts, sizes)
            for seq_id, slot, tail in zip(live_ids, rows, accumulate(sizes)):
                self.states[seq_id] = slot, logits[tail - 1].clone(), hidden[tail - 1].clone()
