import json

import pytest
import torch

from nanovllm.layers.v41_compress import Compressor


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_c2_unfinished_pair_wrap_and_reject_all():
    torch.manual_seed(43)
    tensors = torch.randn(48, 1024, dtype=torch.float32, device='cuda')
    state = torch.zeros(7, 2, 512, dtype=torch.float32, device='cuda')
    c2 = Compressor(2)
    direct = tensors.view(24, 2, 2, 512)
    expected = (direct[:, :, 0].softmax(1) * direct[:, :, 1]).sum(1).bfloat16()
    actual = torch.cat([c2(tensors[a:b], a, state) for a, b in [(0, 1), (1, 2), (2, 13), (13, 29), (29, 42), (42, 43)]])
    torch.testing.assert_close(actual, expected[:21], rtol=0, atol=0)
    c2(torch.randn_like(tensors[43:48]), 43, state)
    replay = c2(tensors[43:48], 43, state)
    torch.testing.assert_close(replay, expected[21:], rtol=0, atol=0)
    print(json.dumps(dict(rows_in=48, rows_out=24, state_bytes=state.nbytes, max_abs=0)))


def test_c1_returns_original_projection():
    projection = torch.ones(9, 512, dtype=torch.bfloat16)
    assert Compressor(1)(projection, 0) is projection
