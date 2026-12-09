from nanovllm import _scheduler_native as native


def make_scheduler(config):
    return native.Scheduler(config.max_num_seqs, config.max_num_batched_tokens, config.max_model_len,
                            config.eos, config.kvcache_block_size, config.num_kvcache_blocks,
                            config.prefill_attempt_interval, config.prefill_watermark,
                            config.stop_preempted_request)


def create_request(scheduler, prompt, params):
    sampling = native.SamplingScalars(params.temperature, params.max_tokens, params.ignore_eos, params.n,
                                      params.request_seed(), params.first_n_token_no_eos,
                                      params.json_schema is not None)
    return scheduler.create(prompt, sampling)


def add_request(scheduler, prompt, params):
    seq = create_request(scheduler, prompt, params)
    scheduler.admit(seq)
    return seq
