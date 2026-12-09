import json
from time import perf_counter
from types import SimpleNamespace

import pytest
import torch

from nanovllm.layers.grouped_moe import GroupedExperts
from nanovllm.models.deepseek_v2 import MoE


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@torch.inference_mode()
def test_grouped_experts_match_loop_and_report_latency():
    torch.manual_seed(32)
    config = SimpleNamespace(hidden_size=2048, n_routed_experts=64, moe_intermediate_size=1408,
                             n_shared_experts=2, num_experts_per_tok=6, norm_topk_prob=False,
                             routed_scaling_factor=1.)
    with torch.device('cuda'):
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            loop = MoE(config)
        finally:
            torch.set_default_dtype(previous)
    grouped = GroupedExperts(loop.experts)

    def run_grouped(x):
        weights, indices = loop.route(x)
        return grouped(x, weights, indices) + loop.shared_experts(x)

    def timed(fn, x):
        for _ in range(2):
            fn(x)
        torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(10):
            fn(x)
        torch.cuda.synchronize()
        return (perf_counter() - start) * 100

    report = {}
    for tokens in (1, 64, 256, 1024):
        x = torch.randn(tokens, config.hidden_size, device='cuda', dtype=torch.bfloat16)
        before, after = loop(x), run_grouped(x)
        torch.testing.assert_close(before, after, atol=.003, rtol=.035)
        report[tokens] = dict(loop_ms=timed(loop, x), grouped_ms=timed(run_grouped, x),
                              max_abs=(before.float() - after.float()).abs().max().item())
    print(json.dumps(report))
