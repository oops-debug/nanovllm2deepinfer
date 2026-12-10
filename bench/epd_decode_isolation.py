"""Replay E/P/D burst prompts with fixed prefill state and varied decode cohorts."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from nanovllm import LLM, SamplingParams
from nanovllm.engine.pd_state import prefill_request, try_admit_completion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--serial', type=Path, required=True)
    parser.add_argument('--batched', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    serial = {r['id']: r for r in json.loads(args.serial.read_text())['requests']}
    batched = {r['id']: r for r in json.loads(args.batched.read_text())['requests']}
    ids = sorted(serial)
    assert len(ids) == 32 and set(ids) == set(batched)
    assert all(serial[i]['tokens'] == batched[i]['tokens'] for i in ids)
    engine = LLM(args.model, enforce_eager=True, max_model_len=1024, max_num_batched_tokens=2048,
                 max_num_seqs=8, gpu_memory_utilization=.53, stop_preempted_request=True)
    manager = engine.scheduler.block_manager
    sampling = SamplingParams(temperature=0., max_tokens=12, ignore_eos=True)
    states = {i: prefill_request(engine, serial[i]['tokens'], sampling) for i in ids}
    assert all(first == serial[i]['output'][0] == batched[i]['output'][0] for i, (first, _) in states.items())
    digests = {i: hashlib.sha256(state.contiguous().view(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
               for i, (_, state) in states.items()}

    def replay(cohorts):
        output = {}
        for cohort in cohorts:
            assert engine.is_finished() and not manager.used_block_ids
            manager.clear_prefix_cache()
            lookup = {}
            for i in cohort:
                seq = try_admit_completion(engine, serial[i]['tokens'], sampling, *states[i])
                assert seq is not None
                lookup[seq] = i
            decode_steps = 0
            while not engine.is_finished():
                rows, scheduled = engine.step()
                assert scheduled in (0, -len(cohort))
                decode_steps += int(scheduled != 0)
                for row in rows:
                    output[lookup[row.seq_id]] = list(row.token_ids)
            assert decode_steps == sampling.max_tokens - 1
            assert not manager.used_block_ids
            engine.step_records.clear()
            engine.request_records.clear()
        assert set(output) == set(ids) and all(len(v) == 12 for v in output.values())
        return output

    runs = []
    singleton = [[i] for i in ids]
    adjacent = [ids[k:k+8] for k in range(0, len(ids), 8)]
    interleaved = [ids[k::4] for k in range(4)]
    reference = None
    for name, cohorts in [('single-before', singleton), ('adjacent', adjacent),
                          ('interleaved', interleaved), ('single-after', singleton)]:
        out = replay(cohorts)
        if reference is None:
            reference = out
        diffs = {i: next(k for k, (a, b) in enumerate(zip(reference[i], out[i])) if a != b)
                 for i in ids if reference[i] != out[i]}
        runs.append(dict(name=name, cohorts=cohorts, outputs=out, first_differences=diffs,
                         matches_archived_serial=[i for i in ids if out[i] == serial[i]['output']],
                         matches_archived_batched=[i for i in ids if out[i] == batched[i]['output']]))
        print(json.dumps({k: v for k, v in runs[-1].items() if k not in ('outputs', 'cohorts')}), flush=True)
    assert runs[0]['outputs'] == runs[-1]['outputs']
    args.output.write_text(json.dumps(dict(prefill_kv_sha256=digests, runs=runs), indent=2) + '\n')


if __name__ == '__main__':
    main()
