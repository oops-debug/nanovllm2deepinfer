"""V4.1 paged KV and per-sequence state storage."""
from collections import deque
from dataclasses import dataclass
from math import lcm

import torch


def align(size, alignment):
    return (size + alignment - 1) // alignment * alignment


@dataclass(frozen=True)
class Region:
    offset: int
    rows: int
    width: int

    def view(self, storage):
        size = self.rows * self.width
        return storage[:, self.offset:self.offset + size].view(-1, self.rows, 1, self.width)


@dataclass(frozen=True)
class LayerLayout:
    index: Region | None
    main: Region | None
    swa: Region
    compressor: Region | None
    page_offset: int
    page_length: int


@dataclass(frozen=True)
class CacheLayout:
    layers: tuple[LayerLayout, ...]
    page_bytes: int
    state_bytes: int
    stored_state_bytes: int

    def allocate(self, pages, slots, device):
        return (torch.zeros((pages, self.page_bytes), dtype=torch.uint8, device=device),
                torch.zeros((slots, self.state_bytes), dtype=torch.uint8, device=device))

    def budget_pages(self, available_bytes, slots):
        if not self.page_bytes:
            return 0
        return max(0, available_bytes - 2 * slots * self.state_bytes) // self.page_bytes


def plan_cache(text, *, layers=None, tokens_per_page=128, rollback=6):
    count = text['num_hidden_layers'] if layers is None else layers
    if not 1 <= count <= text['num_hidden_layers'] or tokens_per_page <= 0 or tokens_per_page % 2 or rollback < 0:
        raise ValueError('invalid layer count, page size, or rollback capacity')
    ratios = text['compress_ratios'][:count]
    if len(ratios) != count or set(ratios) - {0, 1, 2} or text['head_dim'] != 512:
        raise ValueError('expected the V4.1-Flash C0/C1/C2 geometry')
    index_dim = text['index_head_dim']
    if index_dim <= 0 or index_dim % 32:
        raise ValueError('index head width must be a positive multiple of 32')
    index_width = index_dim // 2 + index_dim // 32
    swa_rows = text['sliding_window'] + rollback
    swa_stride = align(swa_rows * 528, 32)
    state_offset = count * swa_stride
    consumer = ratios.index(1) if 1 in ratios else count
    page_offset = 0
    result = []
    main_sources = text['kv_source_layer_ids']
    index_sources = text.get('index_k_source_layer_ids', main_sources)
    for i, ratio in enumerate(ratios):
        start = page_offset
        index = main = compressor = None
        if ratio:
            rows = tokens_per_page // ratio
            index_owner = max((j for j in index_sources if j <= i), default=i)
            main_owner = max((j for j in main_sources if j <= i), default=i)
            if index_owner == i:
                index = Region(page_offset, rows, index_width)
                page_offset += align(rows * index_width, 32)
            else:
                index = result[index_owner].index
            if main_owner == i:
                main = Region(page_offset, rows, 288)
                page_offset += align(rows * 288, 32)
                if ratio > 1:
                    state_rows = ratio + max(0, rollback - 1)
                    compressor = Region(state_offset, state_rows, 2 * 512 * 4)
                    state_offset += state_rows * compressor.width
            else:
                main = result[main_owner].main
                compressor = result[main_owner].compressor
        result.append(LayerLayout(index, main, Region(i * swa_stride, swa_rows, 528),
                                  compressor, start, page_offset - start))
    return CacheLayout(tuple(result), align(page_offset, lcm(128, 288)),
                       align(state_offset, lcm(32, 528)), consumer * swa_stride)


class StateSlots:
    """Lease one state slot per live sequence. Padding always uses slot zero."""

    def __init__(self, max_sequences):
        if max_sequences < 1:
            raise ValueError('max_sequences must be positive')
        self.count = (max_sequences * 6) // 5 + 1
        self._free = deque(range(1, self.count))
        self._owners = {}

    def acquire(self, sequence_id):
        if sequence_id in self._owners:
            raise ValueError('sequence already owns a state slot')
        if not self._free:
            raise RuntimeError('state slots exhausted')
        slot = self._free.popleft()
        self._owners[sequence_id] = slot
        return slot

    def release(self, sequence_id):
        self._free.append(self._owners.pop(sequence_id))

    def fork(self, parent, child, storage):
        parent_slot = self._owners[parent]
        child_slot = self.acquire(child)
        try:
            storage[child_slot].copy_(storage[parent_slot])
        except Exception:
            self.release(child)
            raise
        return child_slot
