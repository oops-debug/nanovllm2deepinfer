import json
from time import perf_counter

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from nanovllm.layers.fp8 import FP8Linear, quantize_activation, quantize_weight, round_activation, swiglu_round_activation
from nanovllm.layers.grouped_moe import GroupedExperts
from nanovllm.models.deepseek_v2 import MLP


def storage_bytes(*tensors):
    return sum(t.nbytes for t in tensors)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@torch.inference_mode()
def test_block_fp8_ampere_correctness_and_storage():
    torch.manual_seed(33)
    linear = nn.Linear(451, 259, bias=False, device='cuda', dtype=torch.bfloat16)
    linear.weight[:128, :128].zero_()
    x = torch.randn(65, 451, device='cuda', dtype=torch.bfloat16)
    x[0].zero_()
    q, scales = quantize_weight(linear.weight)
    tile_n = torch.arange(q.size(0), device='cuda') // 128
    tile_k = torch.arange(q.size(1), device='cuda') // 128
    reconstructed = (q.view(torch.float8_e4m3fn).float() * scales[tile_n[:, None], tile_k[None, :]]).bfloat16()
    rel = ((reconstructed.float() - linear.weight.float()).norm() / linear.weight.float().norm()).item()
    assert rel < .04 and scales[0, 0] == 1
    fp8 = FP8Linear(linear)
    qx, sx = quantize_activation(x)
    x_rounded = (qx.float() * sx).flatten(-2)[..., :x.size(-1)].bfloat16()
    torch.testing.assert_close(round_activation(x), x_rounded, rtol=0, atol=0)
    expected = F.linear(x_rounded, reconstructed)
    actual = fp8(x)
    torch.testing.assert_close(actual, expected, atol=.004, rtol=.016)
    assert actual[0].count_nonzero() == 0

    gate_up = torch.randn(129, 320, device='cuda', dtype=torch.bfloat16)
    gate, up = gate_up.chunk(2, dim=-1)
    torch.testing.assert_close(swiglu_round_activation(gate_up), round_activation(F.silu(gate) * up),
                               atol=.002, rtol=.006)

    experts = nn.ModuleList(MLP(256, 160).to(device='cuda', dtype=torch.bfloat16) for _ in range(8))
    grouped = GroupedExperts(experts)
    before_bytes = storage_bytes(grouped.up, grouped.down)
    x = torch.randn(48, 256, device='cuda', dtype=torch.bfloat16)
    route = torch.randint(8, (len(x), 3), device='cuda')
    weights = torch.randn_like(route, dtype=torch.float32).softmax(-1)
    def latency():
        grouped(x, weights, route)
        torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(30):
            grouped(x, weights, route)
        torch.cuda.synchronize()
        return (perf_counter() - start) * 1000 / 30

    reference = grouped(x, weights, route)
    bf16_ms = latency()
    grouped.quantize()
    result = grouped(x, weights, route)
    fp8_ms = latency()
    after_bytes = storage_bytes(grouped.up, grouped.down, grouped.up_scales, grouped.down_scales)
    assert after_bytes / before_bytes < .51
    relative_output_rmse = ((result.float() - reference.float()).norm() / reference.float().norm()).item()
    assert relative_output_rmse < .09
    print(json.dumps(dict(weight_rel_rmse=rel, grouped_rel_rmse=relative_output_rmse,
                          grouped_bf16_bytes=before_bytes, grouped_fp8_bytes=after_bytes,
                          bf16_ms=bf16_ms, fp8_ms=fp8_ms,
                          linear_max_abs=(actual.float() - expected.float()).abs().max().item())))
