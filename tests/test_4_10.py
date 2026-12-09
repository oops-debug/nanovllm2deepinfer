import json

import pytest
import torch

from nanovllm.layers.v41_dflash import sample_block


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_dflash_block_projection_serial_predecessors_and_confidence():
    device = 'cuda'
    hidden = torch.ones(2, 5, 4, device=device)
    first = torch.tensor([0, 2], device=device)
    lm = torch.zeros(4, 4, device=device)
    embed = torch.eye(4, device=device)
    markov = 4 * embed.roll(1, dims=0)
    confidence = torch.zeros(5, 8, device=device)
    confidence[:, 4:] = torch.arange(4, device=device)
    tokens, probabilities = sample_block(hidden, first, lm, embed, markov, confidence)
    expected = (first[:, None] + torch.arange(1, 6, device=device)) % 4
    assert torch.equal(tokens, expected)
    previous = (expected - 1) % 4
    torch.testing.assert_close(probabilities, previous.float().sigmoid(), rtol=0, atol=0)
    print(json.dumps(dict(requests=len(first), draft_depth=5, matched_drafts=tokens.numel())))
