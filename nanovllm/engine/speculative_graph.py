from bisect import bisect_left
from itertools import accumulate

import torch

from nanovllm.utils.context import reset_context, set_context


class VerificationGraph:
    """Capture target verification with persistent ragged-attention metadata."""

    def __init__(self, runner, feature_layers, device):
        self.model = runner.model
        self.feature_layers = feature_layers
        self.device = device
        self.max_k = runner.config.max_model_len
        self.table_width = (self.max_k + runner.block_size - 1) // runner.block_size
        cap = min(1024, self.max_k)
        self.buckets = [2**i for i in range(cap.bit_length()) if 2**i <= cap]
        self.graphs = {}
        self.max_graphs = 32
        self.replays = 0

    def _capture(self, total, rows, max_q):
        device = self.device
        ids = torch.zeros(total, device=device, dtype=torch.long)
        positions = torch.zeros_like(ids)
        slots = torch.full((total,), -1, device=device, dtype=torch.int32)
        lengths = [min(max_q, max(0, total - i * max_q)) for i in range(rows)]
        cu_q = torch.tensor([0, *accumulate(lengths)], device=device, dtype=torch.int32)
        cu_k = cu_q.clone()
        tables = torch.zeros((rows, self.table_width), device=device, dtype=torch.int32)
        graph = torch.cuda.CUDAGraph()
        set_context(True, cu_q, cu_k, max_q, self.max_k, slots, block_tables=tables)
        try:
            self.model.model(ids, positions, self.feature_layers)
            with torch.cuda.graph(graph):
                hidden, features = self.model.model(ids, positions, self.feature_layers)
        finally:
            reset_context()
        return graph, ids, positions, slots, cu_q, cu_k, tables, hidden, features

    def forward(self, query, positions, context, lengths):
        count = query.numel()
        bucket = bisect_left(self.buckets, count)
        if bucket == len(self.buckets):
            return self.model.model(query, positions, self.feature_layers)
        total = self.buckets[bucket]
        padding = total - count
        max_q = max(max(lengths), padding)
        rows = 1 << len(lengths).bit_length()
        key = total, rows, max_q
        if key not in self.graphs:
            if len(self.graphs) >= self.max_graphs:
                return self.model.model(query, positions, self.feature_layers)
            # Capture uses scratch metadata and never writes to scheduler-owned KV.
            self.graphs[key] = self._capture(*key)
        graph, ids, pos, slots, cu_q, cu_k, tables, hidden, features = self.graphs[key]
        ids[count:].zero_()
        pos[count:].zero_()
        slots[count:].fill_(-1)
        tables.zero_()
        ids[:count].copy_(query)
        pos[:count].copy_(positions)
        slots[:count].copy_(context.slot_mapping)
        n = len(lengths)
        cu_q[:n + 1].copy_(context.cu_seqlens_q)
        cu_k[:n + 1].copy_(context.cu_seqlens_k)
        cu_q[n + 1:].fill_(total)
        cu_k[n + 1:].copy_((context.cu_seqlens_k[-1:] + padding).expand_as(cu_k[n + 1:]))
        tables[:n, :context.block_tables.size(1)].copy_(context.block_tables)
        graph.replay()
        self.replays += 1
        return hidden[:count], features[:count]
