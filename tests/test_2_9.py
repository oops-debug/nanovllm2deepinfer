import itertools
import math

import pytest
import torch

from bench.draft_budget import RuntimeCurve, allocate_on_device, choose_budget


def test_profiled_budget_agrees_with_small_exhaustive_search():
    confidences = [[0.9, 0.65, 0.6], [0.8, 0.7, 0.5], [0.2, 0.3, 0.3]]
    curve = RuntimeCurve((3, 4, 6, 8, 12), (1.0, 1.1, 1.2, 1.4, 2.5))
    def score(lengths):
        tokens = len(lengths) + sum(math.prod(row[:j]) for row, length in zip(confidences, lengths)
                                    for j in range(1, length + 1))
        return tokens / curve.at(len(lengths) + sum(lengths))
    expected = max(score(lengths) for lengths in itertools.product(range(4), repeat=3))
    budget = choose_budget(confidences, curve)
    lengths = allocate_on_device(torch.tensor(confidences), budget).tolist()
    assert sum(lengths) == budget
    assert score(lengths) == pytest.approx(expected)
    assert lengths[0] >= lengths[2]


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_device_allocation_keeps_prefixes_and_caps_lengths(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    confidences = torch.tensor([[1.0, 1.0, 1.0], [0.7, 0.5, 1.0], [0.2, 0.5, 0.9]], device=device)
    caps = torch.tensor([2, 2, 0], device=device)
    assert allocate_on_device(confidences, 0).tolist() == [0, 0, 0]
    assert allocate_on_device(confidences, 3, limits=caps).tolist() == [2, 1, 0]
    assert allocate_on_device(confidences, 9, limits=caps).tolist() == [2, 2, 0]


def test_runtime_curve_cache_matches_signature_and_expires(tmp_path):
    from bench.draft_budget import load_curve, save_curve

    path = tmp_path / 'runtime.json'
    key = dict(batch=16, device='A100')
    curve = RuntimeCurve((16, 32), (0.001, 0.002))
    assert load_curve(path, key, now=1) is None
    save_curve(path, key, curve, now=1)
    assert load_curve(path, key, now=3600) == curve
    assert load_curve(path, key, now=3601) is None
    assert load_curve(path, dict(batch=32), now=2) is None
    path.write_text('{broken')
    assert load_curve(path, key, now=2) is None
