import atexit
import gc
from functools import partial
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.stats import StepRecord, RequestRecord
from nanovllm.engine.step_resources import DeferredRelease, ObjectPool, RequestOutput, SequenceMetadata


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        Sequence.block_size = config.kvcache_block_size
        native_backend = None
        if config.scheduler_backend == 'cpp':
            from nanovllm.engine import native_scheduler as native_backend
        self.native_backend = native_backend
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.overlap = None
        self.inflight = None
        if config.zero_overhead_scheduling and config.draft_model is None:
            from nanovllm.engine.overlap import OverlapRunner
            self.overlap = OverlapRunner(self.model_runner)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config) if native_backend is None else native_backend.make_scheduler(config)
        self.step_records: list[StepRecord] = []
        self.request_records: list[RequestRecord] = []
        self.trace = None
        self.grammar = None
        self._init_step_resources(config.gc_interval_step)
        if self.model_runner.expert_group is not None:
            self.scheduler.dp_vote = self.model_runner.dp_vote
        atexit.register(self.exit)

    def _init_step_resources(self, gc_interval_step=0):
        self.metadata_pool = ObjectPool(SequenceMetadata)
        self.output_pool = ObjectPool(RequestOutput)
        self.deferred = DeferredRelease()
        self.gc_interval_step = gc_interval_step
        self.steps_until_gc = gc_interval_step

    def _release_previous(self, finished):
        self.deferred.release()
        for seq in finished:
            self.scheduler.block_manager.deallocate(seq)
        if self.gc_interval_step:
            self.steps_until_gc -= 1
            if not self.steps_until_gc:
                gc.collect()
                self.steps_until_gc = self.gc_interval_step

    def exit(self):
        self.flush_inflight()
        self.deferred.release()
        if self.grammar is not None:
            self.grammar.close()
        self.model_runner.call("exit")
        self.overlap = None
        self.model_runner.speculative = None
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        if not prompt:
            raise ValueError('prompt must contain at least one token')
        backend = getattr(self, 'native_backend', None)
        seq = backend.create_request(self.scheduler, prompt, sampling_params) if backend else Sequence(prompt, sampling_params)
        if sampling_params.json_schema is None:
            self._admit(seq)
        else:
            from copy import deepcopy
            from nanovllm.engine.grammar import GrammarRequests

            if self.grammar is None:
                runner = self.model_runner
                head = runner.model.lm_head
                self.grammar = GrammarRequests(self.tokenizer, head.num_embeddings, head.weight.device, runner.config.eos)
                runner.grammar = self.grammar
            self.grammar.submit(seq, deepcopy(sampling_params.json_schema), sampling_params.grammar_timeout_s)
        return seq.seq_id

    def _admit(self, seq):
        if getattr(self, 'native_backend', None) is not None:
            self.scheduler.admit(seq)
        else:
            self.scheduler.add(seq)

    def abort_request(self, seq_ids: list[int]):
        if getattr(self, 'grammar', None) is not None:
            self.grammar.abort(seq_ids)
        self.scheduler.abort(seq_ids)

    def step(self):
        """Return borrowed outputs, valid until the next step or engine exit."""
        if not hasattr(self, 'deferred'):
            self._init_step_resources()
        restore_gc = self.gc_interval_step and gc.isenabled()
        if restore_gc:
            gc.disable()
        try:
            grammar = getattr(self, 'grammar', None)
            if grammar is not None:
                grammar.pump(self._admit, idle=self.scheduler.is_finished() and self.inflight is None)
            outputs, num_tokens = self._step()
            if grammar is not None and grammar.failed:
                failures, grammar.failed = grammar.failed, []
                outputs.extend(self._outputs(failures))
            return outputs, num_tokens
        finally:
            if restore_gc:
                gc.enable()

    def _step(self):
        if getattr(self, 'overlap', None) is not None and self.inflight is not None:
            previous = self.inflight
            t0 = perf_counter()
            seqs = self.scheduler.reserve_overlap(previous.seqs)
            if seqs:
                finished, self.scheduler.finished = self.scheduler.finished, []
                return self._launch_overlap(seqs, t0, perf_counter(), [], 0, finished, previous)
            self.flush_inflight()
        t0 = perf_counter()
        seqs, is_prefill = self.scheduler.schedule()
        t1 = perf_counter()
        clone_pairs, self.scheduler.clone_pairs = self.scheduler.clone_pairs, []
        if clone_pairs:
            self.model_runner.call("clone_blocks", clone_pairs)
        finished, self.scheduler.finished = self.scheduler.finished, []
        preempted, self.scheduler.preempted = self.scheduler.preempted, []
        recomputed_tokens, self.scheduler.recomputed_tokens = self.scheduler.recomputed_tokens, 0
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        if seqs and not is_prefill and getattr(self, 'overlap', None) is not None:
            return self._launch_overlap(seqs, t0, t1, preempted, recomputed_tokens, finished, None)
        release_previous = partial(self._release_previous, finished)
        speculative = getattr(self.model_runner, 'speculative', None)
        depths = []
        if speculative is not None:
            speculative.forget(preempted)
            speculative.finish([seq.seq_id for seq in finished])
            if seqs and not is_prefill:
                depths = self.scheduler.reserve_speculative(seqs, speculative.plan(seqs))
                t1 = perf_counter()
                if any(depths):
                    return self._speculative_step(seqs, depths, t0, t1, finished, preempted, recomputed_tokens)
                speculative.forget(seq.seq_id for seq in seqs)
        if seqs:
            if hasattr(self.model_runner, 'run_step'):
                metadata = []
                for seq in seqs:
                    item = self.metadata_pool.acquire()
                    item.seq = seq
                    metadata.append(item)
                try:
                    token_ids = self.model_runner.run_step(metadata, is_prefill, release_previous)
                finally:
                    self.deferred.collect(self.metadata_pool, metadata)
            else:
                token_ids = self.model_runner.call("run", seqs, is_prefill)
                release_previous()
            t2 = perf_counter()
            self.scheduler.postprocess(seqs, token_ids, is_prefill)
            if getattr(self, 'grammar', None) is not None and is_prefill:
                fork_pairs, self.scheduler.fork_pairs = self.scheduler.fork_pairs, []
                for parent, child in fork_pairs:
                    self.grammar.fork(parent, child)
            t3 = perf_counter()
            record = StepRecord(
                is_prefill=is_prefill,
                num_seqs=len(seqs),
                num_tokens=abs(num_tokens),
                wall=t3 - t0,
                cpu_schedule=t1 - t0,
                cpu_postprocess=t3 - t2,
                seq_ids=[seq.seq_id for seq in seqs],
                finished=[seq.seq_id for seq in seqs if seq.is_finished],  # ended in this step; freed in the next
                preempted=preempted,
                recomputed_tokens=recomputed_tokens,
                num_used_blocks=(self.scheduler.block_manager.used_count if getattr(self, 'native_backend', None) is not None
                                 else len(self.scheduler.block_manager.used_block_ids)),
                step_kind='prefill' if is_prefill else 'decode',
                vote_us=getattr(self.scheduler, 'vote_us', 0.),
                **self.model_runner.last_timing,
            )
            self._record_step(record)
        elif getattr(self.model_runner, 'expert_group', None) is not None:
            self.model_runner.run_placeholder(is_prefill, release_previous)
            self._record_step(StepRecord(
                is_prefill=is_prefill, num_seqs=0, num_tokens=0, wall=perf_counter() - t0,
                cpu_schedule=t1 - t0, cpu_postprocess=0., vote_us=self.scheduler.vote_us,
                step_kind='empty_prompt' if is_prefill else 'placeholder', **self.model_runner.last_timing,
            ))
        else:
            release_previous()
        return self._outputs(finished), num_tokens

    def _speculative_step(self, seqs, depths, started, scheduled, finished, preempted, recomputed_tokens):
        runner = self.model_runner.speculative
        if (runner.refresh_overlap and runner.curve is None and self.grammar is None
                and self.scheduler.reserve_speculative_pair(seqs)):
            return self._speculative_pair(seqs, depths, started, scheduled, finished, preempted, recomputed_tokens)
        proposals, features, lengths = runner.verify(seqs, depths)
        ready = perf_counter()
        count = self.scheduler.commit_speculative(seqs, proposals)
        committed = perf_counter()
        if not runner.refresh_overlap:
            runner.refresh(seqs, proposals, features, lengths)
        self._release_previous(finished)
        self._record_step(StepRecord(
            is_prefill=False, num_seqs=len(seqs), num_tokens=count, wall=perf_counter() - started,
            cpu_schedule=scheduled - started, cpu_postprocess=committed - ready,
            **runner.last_timing,
            seq_ids=[seq.seq_id for seq in seqs], finished=[seq.seq_id for seq in seqs if seq.is_finished],
            preempted=preempted, recomputed_tokens=recomputed_tokens,
            num_used_blocks=self.scheduler.block_manager.used_count,
            num_drafted=sum(depths), num_accepted=count - len(seqs)))
        return self._outputs(finished), -count

    def _speculative_pair(self, seqs, depths, started, scheduled, finished, preempted, recomputed_tokens):
        runner = self.model_runner.speculative
        first = runner.verify(seqs, depths, defer=True)
        second = runner.verify(seqs, depths, previous=first, defer=True)
        runner.pipelined_rounds += 1
        count = 0
        for index, (host, ready, events, _, _, times) in enumerate((first, second)):
            ready.synchronize()
            proposals = runner.finish_verification(seqs, depths, host.tolist(), runner.timing(events, times))
            commit_started = perf_counter()
            committed = self.scheduler.commit_speculative(seqs, proposals, index == 0)
            count += committed
            self._record_step(StepRecord(
                is_prefill=False, num_seqs=len(seqs), num_tokens=committed, wall=perf_counter() - started,
                cpu_schedule=scheduled - started if index == 0 else 0.,
                cpu_postprocess=perf_counter() - commit_started, **runner.last_timing,
                seq_ids=[seq.seq_id for seq in seqs], finished=[],
                preempted=preempted if index == 0 else [], recomputed_tokens=recomputed_tokens if index == 0 else 0,
                num_used_blocks=self.scheduler.block_manager.used_count,
                num_drafted=sum(depths), num_accepted=committed - len(seqs)))
        self._release_previous(finished)
        return self._outputs(finished), -count

    def _record_step(self, record):
        self.step_records.append(record)
        if self.trace is not None:
            self.trace(record)

    def _outputs(self, finished):
        outputs = []
        for seq in finished:
            grammar = getattr(self, 'grammar', None)
            structured = grammar is not None and seq.seq_id in grammar.matchers
            if structured:
                grammar.finish(seq.seq_id)
            self.request_records.append(RequestRecord(
                seq_id=seq.seq_id,
                num_prompt_tokens=seq.num_prompt_tokens,
                num_output_tokens=seq.num_completion_tokens,
                arrival_time=seq.arrival_time,
                token_times=seq.token_times,
                num_preemptions=seq.num_preemptions,
                finish_reason=seq.finish_reason,
            ))
            output = self.output_pool.acquire()
            output.seq_id = seq.seq_id
            output.token_ids = seq.completion_token_ids
            output.finish_reason = seq.finish_reason
            output.structured = structured
            outputs.append(output)
        # Keep ownership separate from the list handed to callers.
        self.deferred.collect(self.output_pool, tuple(outputs))
        return outputs

    def _launch_overlap(self, seqs, started, scheduled, preempted, recomputed_tokens, finished, previous):
        from nanovllm.engine.overlap import DecodeState

        state = DecodeState(seqs, started, scheduled - started, preempted, recomputed_tokens)
        logits, temperatures = self.overlap.forward(state, previous)
        self.scheduler.begin_decode(seqs)
        if previous is not None:
            self.flush_inflight()
        # Any finished entries here were absent from the new batch, and the
        # preceding step has already completed its copy before we get here.
        self._release_previous(finished)
        self.overlap.sample(state, logits, temperatures)
        self.inflight = state
        return self._outputs(finished), -len(seqs)

    def flush_inflight(self):
        state = getattr(self, 'inflight', None)
        if state is None:
            return
        token_ids, timing = self.overlap.finish(state)
        was_live = [not seq.is_finished for seq in state.seqs]
        start_post = perf_counter()
        self.scheduler.complete_decode(state.seqs, token_ids)
        end_post = perf_counter()
        self.inflight = None
        self._record_step(StepRecord(
            is_prefill=False, num_seqs=len(state.seqs), num_tokens=len(state.seqs),
            wall=end_post - state.scheduled_at, cpu_schedule=state.schedule_seconds,
            cpu_postprocess=end_post - start_post, seq_ids=[seq.seq_id for seq in state.seqs],
            finished=[seq.seq_id for seq, live in zip(state.seqs, was_live) if live and seq.is_finished],
            preempted=state.preempted, recomputed_tokens=state.recomputed_tokens,
            num_used_blocks=self.scheduler.block_manager.used_count, **timing))

    def is_finished(self):
        grammar = getattr(self, 'grammar', None)
        idle = (getattr(self, 'inflight', None) is None and self.scheduler.is_finished()
                and (grammar is None or not (grammar.pending or grammar.failed)))
        vote = getattr(self.scheduler, 'dp_vote', None)
        return idle if vote is None else not vote(not idle)

    @torch.inference_mode()
    def generate_speculative(self, prompts, draft_model, *, nextn=3, max_tokens=128,
                             temperature=0.6, seed=0, adaptive=False):
        """Run the validated EAGLE path through an existing engine's model runner."""
        from math import isfinite

        from bench.speculative import Experiment
        from nanovllm.models.eagle3 import Eagle3

        if not prompts:
            return []
        runner = self.model_runner
        if runner.world_size != 1 or not self.is_finished():
            raise RuntimeError('fixed-batch speculation requires an idle single-rank engine')
        if adaptive and runner.config.batch_invariant:
            raise ValueError('batch-invariant verification requires a fixed draft depth')
        if not 1 <= nextn <= 32 or max_tokens < 1 or not isfinite(temperature) or temperature < 0:
            raise ValueError('invalid draft depth, output length, or temperature')
        token_prompts = [self.tokenizer.encode(prompt) if isinstance(prompt, str) else prompt for prompt in prompts]
        if any(not prompt for prompt in token_prompts):
            raise ValueError('prompts must contain at least one token')
        longest = max(map(len, token_prompts))
        if longest + max_tokens + nextn > runner.config.max_model_len:
            raise ValueError('prompt, output and provisional draft exceed the model length')
        draft = Eagle3.load(draft_model, device=runner.kv_cache.device)
        experiment = Experiment(runner, draft, len(token_prompts), longest, max_tokens, nextn,
                                temperature, seed, adaptive=adaptive)
        # This fixed-batch path writes directly to the shared physical KV pages.
        self.scheduler.block_manager.clear_prefix_cache()
        if adaptive:
            experiment.profile(token_prompts)
            experiment.generator.manual_seed(seed)
        result = experiment.run(token_prompts)
        return [dict(text=self.tokenizer.decode(tokens), token_ids=tokens,
                      finish_reason='length') for tokens in result['tokens']]

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        pbar = tqdm(total=sum(sp.n for sp in sampling_params), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for result in output:
                owned = result.clone()
                outputs[owned.seq_id] = owned
                pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(result.token_ids, skip_special_tokens=result.structured), "token_ids": result.token_ids,
                    "finish_reason": result.finish_reason} for result in outputs]
        return outputs
