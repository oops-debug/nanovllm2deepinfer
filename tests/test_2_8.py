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


@pytest.mark.parametrize('verified,expected,remaining', [([21], [20, 21], 1), ([21, 99, 42], [20, 21, 99], 2)])
def test_speculative_commit_reclaims_unwritten_pages(verified, expected, remaining):
    from test_2_6 import config, native, native_scheduler

    scheduler = native_scheduler.make_scheduler(config(num_kvcache_blocks=3))
    seq = scheduler.add([1, 2, 3], native.SamplingScalars(1.0, 8, False, 1))
    batch, prefill = scheduler.schedule()
    assert prefill
    scheduler.postprocess(batch, [20], True)
    batch, prefill = scheduler.schedule()
    assert not prefill and scheduler.block_manager.used_count == 1
    assert scheduler.reserve_speculative(batch, [10]) == [6]
    assert scheduler.block_manager.used_count == 3
    assert scheduler.commit_speculative(batch, [verified]) == len(expected) - 1
    assert seq.completion_token_ids == expected
    assert seq.num_cached_tokens == seq.num_tokens - 1
    assert scheduler.block_manager.used_count == remaining
    if 99 in expected:
        assert seq.finish_reason == 'stop'
    else:
        next_batch, prefill = scheduler.schedule()
        assert next_batch == [seq] and not prefill
        assert scheduler.block_manager.used_count == 2


def test_speculative_depth_falls_back_under_kv_pressure():
    from test_2_6 import config, native, native_scheduler

    scheduler = native_scheduler.make_scheduler(config(num_kvcache_blocks=2, max_num_batched_tokens=6))
    for token in (1, 2):
        scheduler.add([token] * 3, native.SamplingScalars(1.0, 8, True, 1))
    batch, prefill = scheduler.schedule()
    assert prefill
    scheduler.postprocess(batch, [10, 20], True)
    batch, prefill = scheduler.schedule()
    assert not prefill
    assert scheduler.reserve_speculative(batch, [3, 3]) == [0, 0]
    assert scheduler.commit_speculative(batch, [[11], [21]]) == 2
    assert scheduler.block_manager.used_count == 2


def test_online_eagle_matches_greedy_and_releases_pages():
    check_online_eagle(adaptive=False)


def check_online_eagle(adaptive):
    import gc
    import os
    import subprocess
    import sys

    model = os.getenv('NANOVLLM_TEST_QWEN3_8B')
    draft = os.getenv('NANOVLLM_TEST_EAGLE3')
    if not model or not draft or not torch.cuda.is_available():
        pytest.skip('requires CUDA and Qwen3-8B / EAGLE-3 checkpoints')
    script = '''
import atexit
import gc
import sys
import torch
from nanovllm import LLM, SamplingParams

model, draft, adaptive = sys.argv[1:]
adaptive = adaptive == 'True'
prompts = ['Write one sentence about the Pacific Ocean.', 'Count to five.', [1]*246 + [2]*9]
params = SamplingParams(temperature=1e-8, max_tokens=24, ignore_eos=True)
results = []
for checkpoint in (None, draft):
    engine = LLM(model, scheduler_backend='cpp', draft_model=checkpoint, max_num_seqs=8,
                 gpu_memory_utilization=.55, max_model_len=512, max_num_batched_tokens=1024,
                 enforce_eager=True, speculative_adaptive=adaptive and checkpoint is not None)
    try:
        engine.model_runner.sampler = lambda logits, temps: logits.argmax(-1)
        planned = []
        if adaptive and checkpoint:
            from nanovllm.engine.draft_budget import RuntimeCurve

            runner = engine.model_runner.speculative
            assert runner.curve is not None
            # Guarantee a mixed-depth step independently of hardware timing noise.
            runner.curve = RuntimeCurve(tuple(range(1, 33)), tuple(1.0 if n <= 5 else 10.0 for n in range(1, 33)))
            original_plan = runner.plan

            def track_plan(batch):
                result = original_plan(batch)
                planned.append(result)
                return result

            runner.plan = track_plan
        for i, prompt in enumerate(prompts):
            if i == 2:
                for _ in range(3):
                    engine.step()
            engine.add_request(prompt, params)
        completed = {}
        while not engine.is_finished():
            outputs, _ = engine.step()
            completed.update((row.seq_id, row.token_ids.copy()) for row in outputs)
        assert len(completed) == 3
        results.append([completed[i] for i in sorted(completed)])
        assert engine.scheduler.block_manager.used_count == 0
        if checkpoint:
            assert sum(row.num_accepted for row in engine.step_records) > 0
            assert not engine.model_runner.speculative.states
            assert len(engine.model_runner.speculative.available) == 8
            if adaptive:
                assert any(len(set(depths)) > 1 for depths in planned), planned
                assert not engine.model_runner.speculative.history
    finally:
        atexit.unregister(engine.exit)
        engine.exit()
        if adaptive and checkpoint:
            del runner, original_plan, track_plan
        del engine
        gc.collect()
        torch.cuda.empty_cache()
assert results[0] == results[1]
assert all(len(row) == 24 for row in results[1])
'''
    gc.collect()
    torch.cuda.empty_cache()
    subprocess.run([sys.executable, '-c', script, model, draft, str(adaptive)], check=True, timeout=240)


@pytest.mark.parametrize('blocks, allowed', [(2, False), (3, True)])
def test_speculative_pair_keeps_pages_until_second_commit(blocks, allowed):
    from test_2_6 import config, native, native_scheduler

    scheduler = native_scheduler.make_scheduler(config(num_kvcache_blocks=blocks))
    seq = scheduler.add([1, 2, 3], native.SamplingScalars(1., 12, True, 1))
    batch, prefill = scheduler.schedule()
    scheduler.postprocess(batch, [20], prefill)
    batch, prefill = scheduler.schedule()
    assert not prefill and scheduler.reserve_speculative(batch, [3]) == [3]
    assert scheduler.block_manager.used_count == 2
    assert scheduler.reserve_speculative_pair(batch) is allowed
    if not allowed:
        assert scheduler.block_manager.used_count == 2
        assert scheduler.commit_speculative(batch, [[21]]) == 1
        assert scheduler.block_manager.used_count == 1
        return

    assert scheduler.block_manager.used_count == 3
    assert scheduler.commit_speculative(batch, [[21, 22, 23, 24]], True) == 4
    assert seq.num_scheduled_tokens == 4
    assert scheduler.block_manager.used_count == 3
    assert scheduler.commit_speculative(batch, [[25]]) == 1
    assert seq.num_cached_tokens == 8
    assert seq.num_scheduled_tokens == 0
    assert scheduler.block_manager.used_count == 2
