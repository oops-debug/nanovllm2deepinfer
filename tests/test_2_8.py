import pytest
import torch

from nanovllm.layers.verify import verify_draft


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_verify_uses_first_rejection_and_respects_padding(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    weights = dict(dtype=torch.float32, device=device)
    target = torch.tensor([[[1, 0], [0, 1], [1, 0]], [[1, 0], [0, 1], [0, 1]],
                           [[1, 0], [1, 0], [0, 1]]], **weights)
    draft = torch.tensor([[[1, 0], [1, 0]]] * 3, **weights)
    proposals = torch.zeros((3, 2), dtype=torch.long, device=device)
    uniforms = torch.full((3, 2), 0.5, **weights)
    lengths = torch.tensor([2, 0, 2], device=device)
    tokens, accepted = verify_draft(target, draft, proposals, uniforms, lengths=lengths)
    assert accepted.tolist() == [1, 0, 2]
    assert tokens.tolist() == [[0, 1, -1], [0, -1, -1], [0, 0, 1]]


def test_rejection_preserves_target_first_token_distribution():
    generator = torch.Generator().manual_seed(273)
    batch = 16000
    p = torch.tensor([0.30, 0.55, 0.15])
    q = torch.tensor([0.80, 0.05, 0.15])
    draft = q.expand(batch, 1, 3)
    target = p.expand(batch, 2, 3)
    proposals = torch.multinomial(q, batch, replacement=True, generator=generator).reshape(batch, 1)
    uniforms = torch.rand((batch, 1), generator=generator)
    result, _ = verify_draft(target, draft, proposals, uniforms, generator=generator)
    empirical = torch.bincount(result[:, 0], minlength=3).float() / batch
    torch.testing.assert_close(empirical, p, atol=0.015, rtol=0)


def test_compact_triton_matches_pytorch_on_rejection_and_full_accept():
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    from nanovllm.layers.verify_triton import verify_compact

    device = 'cuda'
    rng = torch.Generator(device=device).manual_seed(18)
    batch, depth, vocab = 32, 5, 2051
    vocab_ids = torch.arange(1, vocab, 3, device=device)
    inverse = torch.full((vocab,), -1, dtype=torch.int32, device=device)
    inverse[vocab_ids] = torch.arange(vocab_ids.numel(), device=device, dtype=torch.int32)
    q = torch.rand((batch, depth, vocab_ids.numel()), generator=rng, device=device).softmax(dim=-1)
    p = torch.rand((batch, depth + 1, vocab), generator=rng, device=device).softmax(dim=-1)
    q_full = torch.zeros_like(p[:, :depth]).contiguous()
    q_full[:, :, vocab_ids] = q
    p[::2, :depth] = q_full[::2]
    draft_ids = torch.multinomial(q.flatten(0, 1), 1, generator=rng).reshape(batch, depth)
    proposals = vocab_ids[draft_ids]
    uniforms = torch.rand((batch, depth), generator=rng, device=device)
    lengths = torch.arange(batch, device=device) % (depth + 1)
    noise = torch.empty((batch, vocab), device=device).exponential_(generator=rng)
    expected = verify_draft(p, q_full, proposals, uniforms, lengths=lengths, noise=noise)
    result = verify_compact(p, q, proposals, inverse, uniforms, lengths, noise=noise)
    torch.testing.assert_close(result[0], expected[0])
    torch.testing.assert_close(result[1], expected[1], check_dtype=False)
