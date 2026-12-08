import pytest
import torch

xgr = pytest.importorskip('xgrammar')


@pytest.fixture
def matcher():
    info = xgr.TokenizerInfo(['a', 'b', 'c', '<eos>'], stop_token_ids=[3])
    grammar = xgr.GrammarCompiler(info).compile_grammar('root ::= "ab" | "ac"')
    return xgr.GrammarMatcher(grammar)


def test_matcher_rollback_and_fork(matcher):
    assert matcher.accept_token(0)
    before = xgr.allocate_token_bitmask(1, 4)
    matcher.fill_next_token_bitmask(before)
    fork = matcher.fork()
    assert fork.accept_token(2)
    assert matcher.accept_token(1)
    matcher.rollback(1)
    after = xgr.allocate_token_bitmask(1, 4)
    matcher.fill_next_token_bitmask(after)
    torch.testing.assert_close(before, after)
    assert matcher.accept_token(2)
    assert fork.accept_token(3)
    assert not matcher.is_terminated()


def test_packed_mask_matches_boolean_mask(matcher):
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    assert matcher.accept_token(0)
    mask = xgr.allocate_token_bitmask(1, 4)
    matcher.fill_next_token_bitmask(mask)
    logits = torch.arange(4, dtype=torch.float32, device='cuda')[None, :].contiguous()
    xgr.apply_token_bitmask_inplace(logits, mask.cuda(), backend='triton')
    expected = torch.tensor([[-torch.inf, 1., 2., -torch.inf]], device='cuda')
    torch.testing.assert_close(logits, expected)
