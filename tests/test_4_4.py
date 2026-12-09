import json

import pytest
import torch

from nanovllm.layers.v41_index import mqa_scores, page_indices, select_blocks, select_tokens


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_sparse_candidate_rerank_and_paged_mapping():
    torch.manual_seed(44)
    q = torch.randn(3, 4, 128, device='cuda', dtype=torch.bfloat16)
    k = torch.randn(1024, 128, device='cuda', dtype=torch.bfloat16)
    w = torch.randn(3, 4, device='cuda')
    lengths = torch.tensor([0, 35, 1021], device='cuda')
    coarse = mqa_scores(q, k.expand(len(q), -1, -1), w)
    candidates = select_blocks(coarse, lengths, 8, 8)
    selected = select_tokens(q, k, w, lengths, 6, candidates, 8)
    dense = select_tokens(q, k, w, lengths, 6)
    # Candidate scores come from the same queries. At least six blocks are selected,
    # so each of the six best tokens must still have its block in the candidate set.
    torch.testing.assert_close(selected, dense, rtol=0, atol=0)
    tables = torch.arange(15, -1, -1, device='cuda').expand(3, -1)
    physical = page_indices(selected, tables, 64)
    for row in range(3):
        for logical, mapped in zip(selected[row].tolist(), physical[row].tolist(), strict=True):
            assert mapped == (-1 if logical == -1 else (15 - logical // 64) * 64 + logical % 64)
    assert selected[0].eq(-1).all()
    print(json.dumps(dict(keys=1024, rerank_upper_bound=64, topk=6, exact=True)))
