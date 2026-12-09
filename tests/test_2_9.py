import itertools
import math

import pytest
import torch

from nanovllm.engine.draft_budget import RuntimeCurve, allocate_on_device, choose_budget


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
    from nanovllm.engine.draft_budget import load_curve, save_curve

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


def test_speculative_entry_preserves_greedy_tokens_and_invalidates_prefix_cache():
    import atexit
    import os

    from nanovllm import LLM, SamplingParams

    model = os.getenv('NANOVLLM_TEST_QWEN3_8B')
    draft = os.getenv('NANOVLLM_TEST_EAGLE3')
    if not model or not draft or not torch.cuda.is_available():
        pytest.skip('requires CUDA, NANOVLLM_TEST_QWEN3_8B and NANOVLLM_TEST_EAGLE3')
    engine = LLM(model, scheduler_backend='cpp', gpu_memory_utilization=.55, enforce_eager=True)
    try:
        engine.model_runner.sampler = lambda logits, temperatures: logits.argmax(dim=-1)
        prompts = ['Write one sentence about the Pacific Ocean.', 'Count to five.']
        params = SamplingParams(max_tokens=24, ignore_eos=True)
        plain = engine.generate(prompts, params, use_tqdm=False)
        for adaptive in (False, True):
            result = engine.generate_speculative(prompts, draft, max_tokens=24, temperature=0, adaptive=adaptive)
            assert [row['token_ids'] for row in result] == [row['token_ids'] for row in plain]

        prompt = [1] * 256 + [2] * 12
        before = engine.generate([prompt], params, use_tqdm=False)
        engine.step_records.clear()
        assert engine.generate([prompt], params, use_tqdm=False) == before
        assert engine.step_records[0].num_tokens == 12
        engine.generate_speculative([[3] * 270], draft, max_tokens=4, temperature=0)
        engine.step_records.clear()
        assert engine.generate([prompt], params, use_tqdm=False) == before
        assert engine.step_records[0].num_tokens == len(prompt)

        engine.add_request(prompts[0], params)
        with pytest.raises(RuntimeError, match='idle single-rank'):
            engine.generate_speculative(prompts, draft, max_tokens=4)
    finally:
        atexit.unregister(engine.exit)
        engine.exit()
        torch.cuda.empty_cache()


def test_online_adaptive_eagle_replays_mixed_depths():
    from test_2_8 import check_online_eagle

    check_online_eagle(adaptive=True)
