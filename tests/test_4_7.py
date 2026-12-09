import json

import pytest
import torch

from nanovllm.layers.v41_mhc import post_mix, pre_mix, sinkhorn


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_four_streams_and_sinkhorn_marginals():
    torch.manual_seed(47)
    logits = torch.randn(17, 4, 4, device='cuda')
    matrix = sinkhorn(logits)
    row_max = (matrix.sum(-1) - 1).abs().max().item()
    col_max = (matrix.sum(-2) - 1).abs().max().item()
    assert max(row_max, col_max) < 1e-4
    residual = torch.randn(17, 4, 64, device='cuda', dtype=torch.bfloat16)
    pre = torch.randn(17, 4, device='cuda').sigmoid()
    post = torch.randn_like(pre).sigmoid() * 2
    output = pre_mix(residual, pre)
    actual = post_mix(residual, output, post, matrix)
    ref = torch.stack([(matrix[:, :, t, None] * residual.float()).sum(1)
                       + output.float() * post[:, t:t+1] for t in range(4)], dim=1).bfloat16()
    torch.testing.assert_close(actual, ref, atol=.008, rtol=.008)
    print(json.dumps(dict(row_max=row_max, col_max=col_max, output_max=(actual.float()-ref.float()).abs().max().item())))
