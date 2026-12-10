"""Factor prefill cohort and decode batch size on the archived routing forks."""

import argparse
import json
from pathlib import Path

import torch

from bench.dp_balance_live import batch_signature, make_engine, make_requests
from nanovllm import LLM, SamplingParams
from nanovllm.engine.pd_state import select_state_slice, try_admit_completion


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--cohorts', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    pairs = json.loads(args.cohorts.read_text())['pairs']
    engine = make_engine(LLM, args.model)
    runner = engine.model_runner
    manager = engine.scheduler.block_manager
    jobs = make_requests()

    def params(i):
        return SamplingParams(temperature=0., max_tokens=jobs[i][2], ignore_eos=True)

    def capture(members, target):
        manager.clear_prefix_cache()
        submitted = {engine.add_request(jobs[i][1], params(i)): i for i in members}
        target_id = next(seq for seq, i in submitted.items() if i == target)
        batches = []
        try:
            while not engine.is_finished():
                engine.step_records.clear()
                engine.step()
                batches.extend(batch_signature(engine.step_records, submitted))
                for seq in engine.scheduler.running:
                    if seq.seq_id == target_id and seq.num_completion_tokens:
                        assert seq.num_completion_tokens == 1
                        length = len(jobs[target][1])
                        state = select_state_slice(runner.kv_cache, seq.block_table, length).cpu()
                        return (seq.completion_token_ids[0], state), batches
            raise RuntimeError(f'no prefill state for {target}')
        finally:
            engine.abort_request(list(submitted))
            engine.step()
            assert engine.is_finished() and not manager.used_block_ids

    def decode(packets):
        manager.clear_prefix_cache()
        active, batches, outputs = {}, [], {}
        for i, (token, state) in packets.items():
            seq_id = try_admit_completion(engine, jobs[i][1], params(i), token, state)
            assert seq_id is not None
            active[seq_id] = i
        while not engine.is_finished():
            records = engine.step_records
            records.clear()
            completed, _ = engine.step()
            batches.extend(batch_signature(records, active))
            for row in completed:
                assert row.finish_reason == 'length'
                outputs[active.pop(row.seq_id)] = list(row.token_ids)
        assert not active and not manager.used_block_ids
        assert outputs.keys() == packets.keys()
        assert all(len(v) == jobs[i][2] for i, v in outputs.items())
        assert all(not b['prefill'] for b in batches)
        return dict(outputs=outputs, batches=batches)

    companions = {i: capture([i], i)[0] for i in (0, 1, 2, 3)}
    report = []
    for pair in pairs:
        target = pair['request']
        other = {i: kv for i, kv in companions.items() if i != target}
        other = dict(list(other.items())[:3])
        results, states = {}, []
        for side in ('round_robin', 'alternate'):
            cohort = pair[side]['members']
            packet, prefill_batches = capture(cohort, target)
            states.append(packet[1])
            results[side] = dict(cohort=cohort, original=pair[side]['target_original'],
                                 prefill_batches=prefill_batches,
                                 original_first_token_match=packet[0] == pair[side]['target_original'][0],
                                 singleton=decode({target: packet}),
                                 mixed=decode({target: packet, **other}))
        a, b = states
        delta = (a.float() - b.float()).abs()
        prefill_effect = {d: first_difference(*(results[s][d]['outputs'][target] for s in results))
                          for d in ('singleton', 'mixed')}
        decode_effect = {s: first_difference(*(r[d]['outputs'][target] for d in ('singleton', 'mixed')))
                         for s, r in results.items()}
        assert all(i != 0 for i in decode_effect.values())
        report.append(dict(request=target, policy=pair['alternate_policy'], same_rank=pair['same_rank'],
                           companions=list(other), original_difference=first_difference(
                               pair['round_robin']['target_original'], pair['alternate']['target_original']),
                           prefill_effect=prefill_effect, decode_effect=decode_effect, outputs=results,
                           kv_unequal=int(a.ne(b).sum()), kv_elements=a.numel(), kv_max_abs=delta.max().item()))
        print(target, pair['alternate_policy'], prefill_effect, decode_effect, flush=True)

    args.output.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(), pairs=report), indent=2) + '\n')


if __name__ == '__main__':
    main()
