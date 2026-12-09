"""Fuse SWA and compressed-KV index concatenation and offset adjustment."""
import torch
import triton
import triton.language as tl


@triton.jit
def _index_cat(swa, compressed, out, offset, WINDOW: tl.constexpr, TOPK: tl.constexpr,
               SWA_STRIDE: tl.constexpr, CA_STRIDE: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, TILE)
    sw = tl.load(swa + row * SWA_STRIDE + col, col < WINDOW, -1)
    ca = tl.load(compressed + row * CA_STRIDE + col - WINDOW,
                 (col >= WINDOW) & (col < WINDOW + TOPK), -1)
    idx = tl.where(col < WINDOW, sw, tl.where(ca == -1, -1, ca + offset))
    tl.store(out + row * (WINDOW + TOPK) + col, idx, col < WINDOW + TOPK)


def kv_index_cat(swa, compressed, offset):
    if swa.ndim != 2 or compressed.ndim != 2 or len(swa) != len(compressed):
        raise ValueError('expected two index matrices with matching query rows')
    if swa.device != compressed.device or swa.dtype != compressed.dtype:
        raise ValueError('index matrices must share a device and dtype')
    if swa.stride(-1) != 1 or compressed.stride(-1) != 1:
        raise ValueError('expected contiguous columns')
    window, topk = swa.size(1), compressed.size(1)
    out = swa.new_empty((len(swa), window + topk))
    if out.numel():
        _index_cat[(len(swa),)](swa, compressed, out, offset, window, topk, swa.stride(0),
                               compressed.stride(0), triton.next_power_of_2(window + topk))
    return out


def kv_index_cat_ref(swa, compressed, offset):
    return torch.cat((swa, torch.where(compressed == -1, -1, compressed + offset)), dim=-1)
