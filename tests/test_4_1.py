import json
from pathlib import Path

import pytest
import torch

from nanovllm.engine.v41_cache import StateSlots, plan_cache


def fixture():
    return json.loads(Path('tests/fixtures/v41_layout.json').read_text())['text_config']


def test_layout_keeps_heterogeneous_layers_and_state_budget():
    layout = plan_cache(fixture(), layers=4)
    assert [layer.page_length for layer in layout.layers] == [0, 0, 22784, 0]
    assert layout.page_bytes == 23040
    assert layout.stored_state_bytes == 4 * 70752
    assert layout.state_bytes == 312576
    assert layout.budget_pages(10 * layout.page_bytes + 2 * layout.state_bytes, 1) == 10
    assert layout.budget_pages(2 * layout.state_bytes - 1, 1) == 0


def test_state_slots_padding_fork_and_release():
    slots = StateSlots(4)
    assert slots.count == 5
    assert slots.acquire('a') == 1
    storage = torch.arange(slots.count * 16, dtype=torch.uint8).view(slots.count, 16)
    child = slots.fork('a', 'b', storage)
    assert child == 2
    torch.testing.assert_close(storage[child], storage[1])
    slots.release('a')
    assert slots.acquire('c') == 3
    slots.release('b')
    slots.release('c')


def test_state_slots_reject_duplicate_and_exhaustion():
    slots = StateSlots(1)
    assert slots.count == 2
    assert slots.acquire(1) == 1
    with pytest.raises(ValueError):
        slots.acquire(1)
    with pytest.raises(RuntimeError):
        slots.acquire(2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_cuda_regions_share_pages_without_overwriting_neighbors():
    layout = plan_cache(fixture(), layers=4)
    pages, state = layout.allocate(3, 5, 'cuda')
    owner, alias = layout.layers[2:4]
    main, index = owner.main.view(pages), owner.index.view(pages)
    main[1, 17].fill_(29)
    index[1, 17].fill_(31)
    assert alias.main.view(pages)[1, 17].eq(29).all()
    assert alias.index.view(pages)[1, 17].eq(31).all()
    assert pages[0].count_nonzero() == pages[2].count_nonzero() == 0
    assert pages[1].count_nonzero() == 288 + 68
    owner.swa.view(state)[1].fill_(9)
    assert alias.swa.view(state).count_nonzero() == 0
    assert state[0].count_nonzero() == 0
    print(json.dumps(dict(page_bytes=layout.page_bytes, state_bytes=layout.state_bytes,
                          stored_bytes=layout.stored_state_bytes,
                          layer_bytes=[layer.page_length for layer in layout.layers],
                          gpu=torch.cuda.get_device_name())))


@pytest.mark.parametrize('count', [2, 4, 21, 40])
def test_matches_pinned_deepinfer_layout(count):
    from v41_layout_oracle import reference_layout

    import os
    root = Path(os.environ.get('DEEPINFER_REFERENCE', 'reference/DeepInfer'))
    if not (root / 'deepinfer/worker/cache_engine.py').is_file():
        pytest.skip('initialize the pinned DeepInfer source or set DEEPINFER_REFERENCE')
    expected, stored_bytes, page_shape, state_shape = reference_layout(root, fixture(), count, 128, 64)
    layout = plan_cache(fixture(), layers=count)
    actual = [(i, layer.page_offset, layer.page_length) for i, layer in enumerate(layout.layers) if layer.page_length]
    assert actual == expected
    assert layout.stored_state_bytes == stored_bytes
    assert (layout.page_bytes,) == page_shape
    assert (StateSlots(64).count, layout.state_bytes) == state_shape
