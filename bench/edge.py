"""Run the 2.1 baseline edge cases on CPU or with a real CUDA model."""

import argparse
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("a", "b", "c"), required=True)
    parser.add_argument("--max-tokens", type=int, choices=(1, 2), default=1)
    parser.add_argument("--model", help="Local model directory; omit for the CPU probe")
    args = parser.parse_args()

    if not args.model:
        # Bypass the eager GPU imports in the public package for the CPU probe.
        package = ModuleType("nanovllm")
        package.__path__ = [str(Path(__file__).resolve().parents[1] / "nanovllm")]
        sys.modules["nanovllm"] = package
    from nanovllm.engine.scheduler import Scheduler
    from nanovllm.engine.sequence import Sequence
    from nanovllm.sampling_params import SamplingParams

    max_model_len = 4096
    block_size = 256
    capacity = 8 if args.case != "c" else 32
    engine = None
    if args.model:
        from nanovllm import LLM

        engine = LLM(args.model, max_model_len=max_model_len, max_num_seqs=8,
                     max_num_batched_tokens=max_model_len, gpu_memory_utilization=0.10)
        scheduler = engine.scheduler
        capacity = len(scheduler.block_manager.blocks)
    else:
        scheduler = Scheduler(SimpleNamespace(
            max_num_seqs=8, max_num_batched_tokens=16384, eos=-1,
            max_model_len=max_model_len, kvcache_block_size=block_size,
            num_kvcache_blocks=capacity,
        ))
    Sequence.block_size = block_size
    manager = scheduler.block_manager

    def add(token, prompt_len, max_tokens):
        seq = Sequence([token] * prompt_len, SamplingParams(max_tokens=max_tokens, ignore_eos=True))
        scheduler.add(seq)
        return seq

    def snapshot():
        return (f"waiting={[s.seq_id for s in scheduler.waiting]} "
                f"running={[s.seq_id for s in scheduler.running]} "
                f"free_blocks={len(manager.free_block_ids)}/{capacity} "
                f"used={sorted(manager.used_block_ids)}")

    victim = None
    if args.case == "a":
        add(10, 128, 2)
        add(11, capacity * block_size + 1, 2)
        add(12, 128, 2)
    elif args.case == "b":
        add(10, 300, 6)
        victim = add(11, 300, 6)
        add(12, 300, 6)
    else:
        add(10, max_model_len, args.max_tokens)

    backend = "CUDA" if engine is not None else "CPU"
    print(f"case={args.case} {backend} baseline block_size={block_size} {snapshot()}")
    try:
        for step in range(20):
            if scheduler.is_finished():
                break
            if step == 4 and victim is not None:
                print(f"remove seq={victim.seq_id} block_table={victim.block_table}")
                scheduler.running.remove(victim)
            seqs, is_prefill = scheduler.schedule()
            print(f"step={step} {'prefill' if is_prefill else 'decode'} "
                  f"scheduled={[s.seq_id for s in seqs]} {snapshot()}")
            if engine is None and args.case == "c" and not is_prefill:
                # Simulate only the shape-sensitive graph buffer assignment,
                # with a CPU tensor. This does not run ModelRunner or CUDA.
                import torch

                captured_width = (max_model_len + block_size - 1) // block_size
                block_table = torch.tensor([seqs[0].block_table], dtype=torch.int32)
                print(f"graph_width={captured_width} block_table_width={block_table.size(1)}")
                graph_table = torch.empty((1, captured_width), dtype=torch.int32)
                graph_table[:, :block_table.size(1)] = block_table
            token_ids = (engine.model_runner.call("run", seqs, is_prefill)
                         if engine is not None else [42] * len(seqs))
            scheduler.postprocess(seqs, token_ids, is_prefill)
            print(f"step={step} finished={[s.seq_id for s in scheduler.finished]}")
            scheduler.finished.clear()
        else:
            raise RuntimeError("experiment exceeded its 20-step bound")
    finally:
        print(f"final: {snapshot()}")


if __name__ == "__main__":
    main()
