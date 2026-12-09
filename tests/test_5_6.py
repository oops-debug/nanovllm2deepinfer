import pytest
import torch

from nanovllm.engine.pd_state import load_state, select_state_slice


@pytest.mark.parametrize('length', [255, 256, 257, 513])
def test_state_remaps_pages_and_preserves_unused_tail(length):
    cache = torch.arange(2 * 5 * 256 * 2, dtype=torch.float32).view(1, 2, 5, 256, 2)
    blocks = (length + 255) // 256
    source = [4, 0, 2][:blocks]
    target = [1, 3, 0][:blocks]
    state = select_state_slice(cache, source, length)
    restored = torch.full_like(cache, -1)
    load_state(restored, target, state)
    assert torch.equal(select_state_slice(restored, target, length), state)
    if length % 256:
        assert restored[:, :, target[-1], length % 256:].eq(-1).all()


def test_invalid_state_leaves_destination_unchanged():
    cache = torch.zeros(1, 2, 5, 256, 2)
    with pytest.raises(ValueError, match='four dimensions'):
        load_state(cache, [0], torch.ones(5))
    assert not cache.any()
