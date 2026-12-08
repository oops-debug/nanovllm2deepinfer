from types import SimpleNamespace

import pytest
import torch

from nanovllm.engine.model_runner import ModelRunner
from nanovllm.layers.fused_sample import sample_topk


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA sampling')
def test_seeded_sampler_is_independent_of_row_order():
    generator = torch.Generator(device='cuda').manual_seed(19)
    logits = torch.randn(31, 128, generator=generator, device='cuda')
    seeds = torch.arange(31, device='cuda') - 2**63
    positions = torch.arange(31, device='cuda') + 97
    kwargs = dict(top_k=64, top_p=.9)
    tokens, scores = sample_topk(logits, seeds, positions, **kwargs)
    permutation = torch.arange(30, -1, -1, device='cuda')
    other, other_scores = sample_topk(logits[permutation], seeds[permutation], positions[permutation], **kwargs)
    torch.testing.assert_close(tokens[permutation], other, atol=0, rtol=0)
    torch.testing.assert_close(scores[permutation], other_scores, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA sampling')
def test_greedy_masks_eos_only_for_early_positions():
    runner = ModelRunner.__new__(ModelRunner)
    runner.config = SimpleNamespace(eos=1, sampler_force_topk=0, sampler_top_p=1.)
    logits = torch.tensor([[0., 8., 3.], [0., 8., 3.]], device='cuda')
    seqs = [SimpleNamespace(num_prompt_tokens=7, num_tokens=position, temperature=0., seed=4,
                            first_n_token_no_eos=2, ignore_eos=False) for position in (8, 9)]
    sampled = runner.sample_sequences(logits, None, seqs, False)
    assert sampled.tolist() == [2, 1]
    assert logits[:, 1].tolist() == [8., 8.]
