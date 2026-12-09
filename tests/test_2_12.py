import gc
import os

import pytest
import torch

from nanovllm.layers.fixed_linear import fixed_linear


def test_fixed_linear_keeps_row_unchanged_across_tiles():
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    generator = torch.Generator(device='cuda').manual_seed(12)
    x = torch.randn(64, 128, device='cuda', dtype=torch.bfloat16, generator=generator)
    weights = torch.randn(129, 128, device='cuda', dtype=torch.bfloat16, generator=generator)
    result = fixed_linear(x, weights, output_dtype=torch.float32)
    for row in (0, 15, 16, 63):
        single = fixed_linear(x[row:row + 1], weights, output_dtype=torch.float32)
        torch.testing.assert_close(single[0], result[row], atol=0, rtol=0)


@pytest.mark.parametrize('eager', [False, True])
def test_qwen3_batch_invariant_generation(eager):
    model = os.getenv('NANOVLLM_TEST_QWEN3_8B')
    if not model or not torch.cuda.is_available():
        pytest.skip('requires an A100 and NANOVLLM_TEST_QWEN3_8B')
    gc.collect()
    torch.cuda.empty_cache()
    check_generation(model, eager)


def check_generation(model, eager):
    from nanovllm import LLM, SamplingParams

    engine = LLM(model, scheduler_backend='cpp', batch_invariant=True, enforce_eager=eager,
                 sampler_force_topk=4096, max_num_seqs=64, gpu_memory_utilization=.55)
    try:
        prompt = 'Write one sentence about the Pacific Ocean.'
        other = ['Count to five. ' * (i % 8 + 1) for i in range(63)]
        for temperature in (0, 1):
            params = SamplingParams(temperature=temperature, seed=13, max_tokens=24, ignore_eos=True)
            single = engine.generate([prompt], params, use_tqdm=False)[0]['token_ids']
            mixed = engine.generate([*other, prompt], params, use_tqdm=False)[-1]['token_ids']
            assert len(single) == 24
            assert single == mixed
    finally:
        import atexit

        atexit.unregister(engine.exit)
        engine.exit()

@pytest.mark.parametrize('eager, overlap', [(True, False), (False, False), (True, True), (False, True)])
def test_batch_invariant_online_fixed_depth(eager, overlap):
    import atexit

    from nanovllm import LLM, SamplingParams

    model = os.getenv('NANOVLLM_TEST_QWEN3_8B')
    draft = os.getenv('NANOVLLM_TEST_EAGLE3')
    if not model or not draft or not torch.cuda.is_available():
        pytest.skip('requires CUDA and Qwen3-8B / EAGLE-3 checkpoints')
    gc.collect()
    torch.cuda.empty_cache()
    engine = LLM(model, scheduler_backend='cpp', batch_invariant=True, enforce_eager=eager,
                 draft_model=draft, zero_overhead_scheduling=overlap, max_num_seqs=64, max_model_len=512,
                 max_num_batched_tokens=1024, gpu_memory_utilization=.55)
    try:
        prompt = 'Write one sentence about the Pacific Ocean.'
        other = ['Count to five. ' * (i % 8 + 1) for i in range(63)]
        params = SamplingParams(temperature=0, max_tokens=12, ignore_eos=True)
        tokens = []
        for prompts in ([prompt], [*other, prompt]):
            engine.step_records.clear()
            tokens.append(engine.generate(prompts, params, use_tqdm=False)[-1]['token_ids'])
            assert sum(step.num_accepted for step in engine.step_records) > 0
            assert engine.scheduler.block_manager.used_count == 0
        assert len(tokens[0]) == 12
        assert tokens[0] == tokens[1]
        graph = engine.model_runner.speculative.target_graph
        assert graph is None if eager else graph.replays > 0
        assert bool(engine.model_runner.speculative.overlapped_refreshes) == overlap
        assert bool(engine.model_runner.speculative.pipelined_rounds) == overlap
    finally:
        atexit.unregister(engine.exit)
        engine.exit()
        torch.cuda.empty_cache()
