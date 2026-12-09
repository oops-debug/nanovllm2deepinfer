import torch
import triton
import triton.language as tl


@triton.jit
def _linear(x, w, bias, out, rows, N: tl.constexpr, K: tl.constexpr,
            HAS_BIAS: tl.constexpr, M_TILE: tl.constexpr, N_TILE: tl.constexpr, K_TILE: tl.constexpr):
    m = tl.program_id(0) * M_TILE + tl.arange(0, M_TILE)
    n = tl.program_id(1) * N_TILE + tl.arange(0, N_TILE)
    k = tl.arange(0, K_TILE)
    acc = tl.full((M_TILE, N_TILE), 0., tl.float32)
    for base in range(tl.cdiv(K, K_TILE)):
        feature = base * K_TILE + k
        a = tl.load(x + m[:, None] * K + feature[None, :], (m[:, None] < rows) & (feature[None, :] < K), 0)
        b = tl.load(w + n[None, :] * K + feature[:, None], (n[None, :] < N) & (feature[:, None] < K), 0)
        acc = tl.dot(a, b, acc, input_precision='ieee')
    if HAS_BIAS:
        acc += tl.load(bias + n, n < N, 0).to(tl.float32)[None, :]
    tl.store(out + m[:, None] * N + n[None, :], acc, (m[:, None] < rows) & (n[None, :] < N))


def fixed_linear(x, weight, bias=None, *, output_dtype=None):
    width, features = weight.shape
    x = x.contiguous().view(-1, features)
    result = torch.empty((x.shape[0], width), device=x.device, dtype=output_dtype or x.dtype)
    # Choose from the weight dimensions alone so batch size cannot change the kernel layout.
    if width >= 16384:
        rows_per_tile, columns_per_tile, features_per_tile = 64, 128, 32
    else:
        rows_per_tile, columns_per_tile, features_per_tile = 32, 128, 64
    grid = (triton.cdiv(x.shape[0], rows_per_tile), triton.cdiv(width, columns_per_tile))
    _linear[grid](x, weight, weight if bias is None else bias, result, x.shape[0], width, features,
                  bias is not None, rows_per_tile, columns_per_tile, features_per_tile, num_warps=4)
    return result
