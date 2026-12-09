import json

import pytest
import torch

from nanovllm.layers.v41_engram import compressed_ids, fetch_local, ngram_indices


def test_vocab_normalization_and_invalid_utf8():
    ids = compressed_ids(['Café', 'cafe', '  CAFÉ ', '\ufffd', '\ufffd'], ['a', 'b', 'c', 'd', 'e'])
    assert ids == [0, 0, 0, 1, 2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_hash_offsets_and_local_fetch():
    tokens = torch.tensor([[3, 2, 2, 2], [5, 3, 2, 2], [7, 5, 3, 2]], device='cuda')
    multipliers = torch.tensor([11, 13, 17, 19], device='cuda')
    sizes = torch.tensor([[11, 13], [17, 19], [23, 29]], device='cuda')
    expected_indices = []
    for row in tokens.tolist():
        combined, offset, indices = row[0] * 11, 0, []
        for previous, multiplier, tables in zip(row[1:], [13, 17, 19], sizes.tolist(), strict=True):
            combined ^= previous * multiplier
            for size in tables:
                indices.append(offset + combined % size)
                offset += size
        expected_indices.append(indices)
    actual = ngram_indices(tokens, multipliers, sizes)
    assert actual.tolist() == expected_indices
    table = torch.arange(112 * 16, dtype=torch.float32).view(112, 16)
    gathered = fetch_local(actual, table, 'cuda')
    torch.testing.assert_close(gathered.cpu(), table[expected_indices, :])
    print(json.dumps(dict(rows=gathered.size(0), hashes_per_token=gathered.size(1), exact=True)))
