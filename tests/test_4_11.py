import json

import pytest
import torch
from triton.testing import do_bench_cudagraph

from nanovllm.layers.v41_index_cat import kv_index_cat, kv_index_cat_ref


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('rows,window,topk', [(5, 7, 19), (256, 128, 512), (16384, 128, 512)])
def test_index_cat_matches_torch_and_reports_latency(rows, window, topk):
    torch.manual_seed(411)
    swa = torch.randint(-1, 100, (rows, window + 3), device='cuda', dtype=torch.int32)[:, :window]
    compressed = torch.randint(-1, 1024, (rows, topk + 5), device='cuda', dtype=torch.int32)[:, :topk]
    compressed[:, -1] = -1
    expected = kv_index_cat_ref(swa, compressed, 999)
    actual = kv_index_cat(swa, compressed, 999)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if rows > 5:
        baseline = do_bench_cudagraph(lambda: kv_index_cat_ref(swa, compressed, 999), rep=30)
        fused = do_bench_cudagraph(lambda: kv_index_cat(swa, compressed, 999), rep=30)
        print(json.dumps(dict(rows=rows, torch_ms=baseline, triton_ms=fused)))
