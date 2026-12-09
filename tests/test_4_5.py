import json

import pytest
import torch

from nanovllm.layers.v41_yoco import compact_boundary, consumer_rows


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_yoco_consumer_matches_masked_rows_and_shared_projection():
    torch.manual_seed(45)
    chunks = [(0, 529, 529), (0, 40, 1024), (67, 60, 127)]
    hidden = torch.randn(sum(length for _, length, _ in chunks), 64, device='cuda')
    residual = hidden.reshape(-1, 4, 16)
    w = torch.randn(64, 32, device='cuda')
    rows = consumer_rows(chunks, 140, hidden.device)
    expected = torch.cat((torch.arange(389, 529), torch.tensor([568]), torch.arange(569, 629))).cuda()
    torch.testing.assert_close(rows, expected)
    compact, compact_residual = compact_boundary(hidden, residual, rows)
    torch.testing.assert_close(compact_residual, residual[expected])
    torch.testing.assert_close(compact @ w, (hidden @ w)[expected])
    print(json.dumps(dict(producer_rows=len(hidden), consumer_rows=len(compact), keep_tokens=140)))
