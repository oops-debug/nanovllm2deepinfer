"""Measure page-batched H2D when launched after decode compute begins."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.profiler import ProfilerActivity, profile

from bench.pd_mixed import workload
from nanovllm import LLM, SamplingParams
from nanovllm.engine.pd_state import try_admit_completion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--inputs', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--repeats', type=int, default=10)
    args = parser.parse_args()
    engine = LLM(str(args.model), enforce_eager=True, max_model_len=2048,
                 max_num_seqs=16, max_num_batched_tokens=4096,
                 gpu_memory_utilization=.53, stop_preempted_request=True)
    jobs = [j for j in workload() if j['group'] == 0]
    inputs = {j['id']: torch.load(args.inputs / f"kv-{j['id']}.pt",
                                  map_location='cpu', weights_only=True) for j in jobs}
    expected = json.loads((args.inputs / 'decode.json').read_text())[0]['output']
    source = torch.cat([inputs[i]['state'] for i in (8, 9, 10, 11)], dim=0)
    assert source.size(2) % 256 == 0
    pages = source.size(2) // 256
    page_shape = (*source.shape[:2], pages, 256, source.size(3))
    pinned = source.reshape(page_shape).pin_memory()
    cache = engine.model_runner.kv_cache
    destination = torch.empty((*source.shape[:2], pages, 256, source.size(3)),
                              dtype=cache.dtype, device=cache.device)
    copy_stream = torch.cuda.Stream()
    decode_stream = torch.cuda.current_stream()
    expected_kv = source

    def submit_copy(start_event, end_event):
        with torch.cuda.stream(copy_stream):
            start_event.record()
            destination.copy_(pinned, non_blocking=True)
            end_event.record()

    def once(mode, *, trace=False):
        engine.scheduler.block_manager.clear_prefix_cache()
        engine.step_records.clear()
        seq_to_job = {}
        for job in jobs:
            params = SamplingParams(temperature=0., max_tokens=job['output'], ignore_eos=True)
            packet = inputs[job['id']]
            seq = try_admit_completion(engine, job['prompt'], params,
                                       packet['first'], packet['state'])
            assert seq is not None
            seq_to_job[seq] = str(job['id'])
        torch.cuda.synchronize()
        copy_start = torch.cuda.Event(enable_timing=True)
        copy_end = torch.cuda.Event(enable_timing=True)
        decode_start = torch.cuda.Event(enable_timing=True)
        decode_end = torch.cuda.Event(enable_timing=True)
        hook_handles = []
        overall_start = perf_counter()
        if mode == 'serial':
            submit_copy(copy_start, copy_end)
            copy_end.synchronize()
        else:
            first_layer = engine.model_runner.model.model.layers[0]

            def launch_after_first_layer(_module, _inputs, _output):
                nonlocal hook_handles
                hook_handles[0].remove()
                decode_stream.record_event(layer_done)
                copy_stream.wait_event(layer_done)
                submit_copy(copy_start, copy_end)

            layer_done = torch.cuda.Event()
            hook_handles.append(first_layer.register_forward_hook(launch_after_first_layer))

        output = {}
        trace_context = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) if trace else None
        if trace_context:
            trace_context.__enter__()
        decode_start.record(decode_stream)
        rows, _ = engine.step()
        for row in rows:
            output[seq_to_job[row.seq_id]] = list(row.token_ids)
        decode_end.record(decode_stream)
        decode_end.synchronize()
        first_step_wall_ms = (perf_counter() - overall_start) * 1000
        if trace_context:
            trace_context.__exit__(None, None, None)
            trace_context.export_chrome_trace(str(args.output / 'layer0-overlap-trace.json'))
            trace_context = None
        while not engine.is_finished():
            rows, _ = engine.step()
            for row in rows:
                output[seq_to_job[row.seq_id]] = list(row.token_ids)
        copy_end.synchronize()
        wall_ms = (perf_counter() - overall_start) * 1000
        actual_kv = destination.flatten(2, 3).cpu()
        assert torch.equal(actual_kv, expected_kv)
        assert output == expected
        assert not engine.scheduler.block_manager.used_block_ids
        imported_outputs = {}
        engine.scheduler.block_manager.clear_prefix_cache()
        for local, request_id in enumerate((8, 9, 10, 11)):
            job = next(j for j in jobs if j['id'] == request_id)
            state = destination[local:local+1].flatten(2, 3)[:, :, :len(job['prompt'])].cpu()
            assert torch.equal(state, inputs[request_id]['state'])
            params = SamplingParams(temperature=0., max_tokens=job['output'], ignore_eos=True)
            seq = try_admit_completion(engine, job['prompt'], params,
                                       inputs[request_id]['first'], state)
            assert seq is not None
            seq_to_job[seq] = str(request_id)
        while not engine.is_finished():
            rows, _ = engine.step()
            for row in rows:
                imported_outputs[seq_to_job[row.seq_id]] = list(row.token_ids)
        expected_imported = {str(i): expected[str(i)] for i in (8, 9, 10, 11)}
        assert imported_outputs == expected_imported
        assert not engine.scheduler.block_manager.used_block_ids
        return dict(mode=mode, wall_ms=wall_ms, first_step_wall_ms=first_step_wall_ms,
                    bytes=source.nbytes,
                    h2d_ms=copy_start.elapsed_time(copy_end),
                    decode_event_ms=decode_start.elapsed_time(decode_end),
                    token_match=True, kv_bitwise_equal=True,
                    imported_continuations_match=True,
                    imported_outputs=imported_outputs,
                    outputs=output)

    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(args.repeats):
        for mode in (('serial', 'layer0') if i % 2 == 0 else ('layer0', 'serial')):
            row = once(mode, trace=(i == 0 and mode == 'layer0'))
            row['repetition'] = i
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != 'outputs'}), flush=True)
    payload = dict(rows=rows, medians={mode: {
        'wall_ms': median(x['wall_ms'] for x in rows if x['mode'] == mode),
        'h2d_ms': median(x['h2d_ms'] for x in rows if x['mode'] == mode),
        'decode_event_ms': median(x['decode_event_ms'] for x in rows if x['mode'] == mode)}
        for mode in ('serial', 'layer0')})
    (args.output / 'result.json').write_text(json.dumps(payload, indent=2) + '\n')


if __name__ == '__main__':
    main()
