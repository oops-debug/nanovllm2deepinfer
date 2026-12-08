import os
import subprocess
import sys
from pathlib import Path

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
    subprocess.run([sys.executable, str(Path(__file__).resolve()), model, str(int(eager))], check=True)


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


if __name__ == '__main__':
    check_generation(sys.argv[1], bool(int(sys.argv[2])))
