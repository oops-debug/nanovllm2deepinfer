"""Export/import V2-Lite latent KV at the prefill/decode boundary."""

import torch

from nanovllm.engine.sequence import Sequence, SequenceStatus


def select_state_slice(cache, page_ids, hit_tokens):
    block_size = cache.size(3)
    pages = (hit_tokens + block_size - 1) // block_size
    if hit_tokens < 1 or len(page_ids) != pages:
        raise ValueError('page table must cover the cached prefix')
    return cache[:, :, page_ids].flatten(2, 3)[:, :, :hit_tokens].contiguous()


def load_state(cache, page_ids, state):
    block_size = cache.size(3)
    if state.ndim != 4:
        raise ValueError('KV state must have four dimensions')
    hit_tokens = state.size(2)
    if (state.shape[:2] != cache.shape[:2] or state.size(-1) != cache.size(-1)
            or state.dtype != cache.dtype or not hit_tokens
            or len(page_ids) != (hit_tokens + block_size - 1) // block_size):
        raise ValueError('incompatible KV state or destination page table')
    for layer in range(cache.size(1)):
        for index, page in enumerate(page_ids):
            part = state[:, layer, index * block_size:(index + 1) * block_size]
            cache[:, layer, page, :part.size(1)].copy_(part)


def prefill_request(engine, prompt, sampling, cached_prefix=None, *, prefix_transfer=None):
    runner = engine.model_runner
    if not 0 < len(prompt) < min(runner.config.max_model_len, runner.config.max_num_batched_tokens + 1):
        raise ValueError('prompt does not fit in one prefill')
    seq = Sequence(prompt, sampling)
    manager = engine.scheduler.block_manager
    if len(manager.free_block_ids) < seq.num_blocks:
        raise RuntimeError('prefill has insufficient immediately available KV pages')
    manager.allocate(seq, 0)
    try:
        if cached_prefix is not None:
            length = cached_prefix.size(2)
            if length <= 0 or length >= len(prompt) or length % manager.block_size:
                raise ValueError('cached prefix must contain only complete pages and leave a suffix')
            pages = seq.block_table[:length // manager.block_size]
            if prefix_transfer is None:
                load_state(runner.kv_cache, pages, cached_prefix)
            seq.num_cached_tokens = length
        seq.num_scheduled_tokens = len(prompt) - seq.num_cached_tokens
        if cached_prefix is not None and prefix_transfer is not None:
            with prefix_transfer(runner, pages, cached_prefix):
                first, = runner.run([seq], True)
        else:
            first, = runner.run([seq], True)
        state = select_state_slice(runner.kv_cache, seq.block_table, len(prompt)).cpu()
        return first, state
    finally:
        manager.deallocate(seq)


def try_admit_completion(engine, prompt, sampling, first, state):
    if not prompt or sampling.n != 1 or sampling.max_tokens < 2 or not sampling.ignore_eos:
        raise ValueError('handoff requires one continuation with ignore_eos and at least two output tokens')
    runner = engine.model_runner
    if len(prompt) + sampling.max_tokens > runner.config.max_model_len or state.ndim != 4 or state.size(2) != len(prompt):
        raise ValueError('imported state or requested continuation length does not match the prompt')
    scheduler = engine.scheduler
    manager = scheduler.block_manager
    seq = Sequence(prompt, sampling)
    if len(manager.free_block_ids) <= seq.num_blocks or len(scheduler.running) >= scheduler.max_num_seqs:
        return None
    manager.allocate(seq, 0)
    try:
        load_state(runner.kv_cache, seq.block_table, state)
    except Exception:
        manager.deallocate(seq)
        raise
    seq.num_cached_tokens = len(prompt)
    seq.append_token(first)
    seq.status = SequenceStatus.RUNNING
    seq.is_prefill = False
    scheduler.running.append(seq)
    return seq.seq_id
