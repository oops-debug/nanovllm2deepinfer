import pytest
import torch

xgr = pytest.importorskip('xgrammar')


@pytest.fixture
def matcher():
    info = xgr.TokenizerInfo(['a', 'b', 'c', '<eos>'], stop_token_ids=[3])
    grammar = xgr.GrammarCompiler(info).compile_grammar('root ::= "ab" | "ac"')
    return xgr.GrammarMatcher(grammar)


def test_matcher_rollback_and_fork(matcher):
    assert matcher.accept_token(0)
    before = xgr.allocate_token_bitmask(1, 4)
    matcher.fill_next_token_bitmask(before)
    fork = matcher.fork()
    assert fork.accept_token(2)
    assert matcher.accept_token(1)
    matcher.rollback(1)
    after = xgr.allocate_token_bitmask(1, 4)
    matcher.fill_next_token_bitmask(after)
    torch.testing.assert_close(before, after)
    assert matcher.accept_token(2)
    assert fork.accept_token(3)
    assert not matcher.is_terminated()


def test_packed_mask_matches_boolean_mask(matcher):
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    assert matcher.accept_token(0)
    mask = xgr.allocate_token_bitmask(1, 4)
    matcher.fill_next_token_bitmask(mask)
    logits = torch.arange(4, dtype=torch.float32, device='cuda')[None, :].contiguous()
    xgr.apply_token_bitmask_inplace(logits, mask.cuda(), backend='triton')
    expected = torch.tensor([[-torch.inf, 1., 2., -torch.inf]], device='cuda')
    torch.testing.assert_close(logits, expected)


def test_engine_structured_generation_fork_and_timeout():
    import json
    import os
    import subprocess
    import sys

    model = os.getenv('NANOVLLM_TEST_QWEN3_06B')
    if not model or not torch.cuda.is_available():
        pytest.skip('requires CUDA and NANOVLLM_TEST_QWEN3_06B')
    script = '''
import json
import sys
import jsonschema
from bench.structured import SCHEMA
from nanovllm import LLM, SamplingParams

engine = LLM(sys.argv[1], scheduler_backend='cpp', gpu_memory_utilization=.3, zero_overhead_scheduling=True)
params = [SamplingParams(temperature=0, max_tokens=64, json_schema=SCHEMA, n=2),
          SamplingParams(temperature=0, max_tokens=4),
          SamplingParams(temperature=0, json_schema=SCHEMA, grammar_timeout_s=0)]
outputs = engine.generate(['Return a JSON answer with the field answer set to yes.', 'Count to four.', 'Return JSON.'],
                          params, use_tqdm=False)
assert len(outputs) == 4, outputs
for row in (outputs[0], outputs[3]):
    jsonschema.validate(json.loads(row['text']), SCHEMA)
    assert row['finish_reason'] == 'stop', row
assert len(outputs[1]['token_ids']) == 4
assert outputs[2]['finish_reason'] == 'xgrammar runtime errors or timeout', outputs
assert not engine.grammar.pending and not engine.grammar.matchers
'''
    subprocess.run([sys.executable, '-c', script, model], check=True)


def test_online_eagle_with_structured_fork():
    import os
    import subprocess
    import sys

    model = os.getenv('NANOVLLM_TEST_QWEN3_8B')
    draft = os.getenv('NANOVLLM_TEST_EAGLE3')
    if not model or not draft or not torch.cuda.is_available():
        pytest.skip('requires CUDA and Qwen3-8B / EAGLE-3 checkpoints')
    script = '''
import json
import sys
from jsonschema import validate
from bench.structured import SCHEMA
from nanovllm import LLM, SamplingParams

engine = LLM(sys.argv[1], draft_model=sys.argv[2], scheduler_backend='cpp', enforce_eager=True,
             max_num_seqs=8, max_model_len=512, max_num_batched_tokens=1024, gpu_memory_utilization=.55)
structured_drafts = []
verify = engine.model_runner.speculative.verify

def track_verify(batch, depths):
    structured_drafts.extend(depth for seq, depth in zip(batch, depths)
                             if seq.seq_id in engine.grammar.matchers)
    return verify(batch, depths)

engine.model_runner.speculative.verify = track_verify
schema = SamplingParams(temperature=0, max_tokens=64, json_schema=SCHEMA, n=2)
plain = SamplingParams(temperature=0, max_tokens=24, ignore_eos=True)
rows = engine.generate(['Return a JSON answer with the field answer set to yes.', 'Count to four.'],
                       [schema, plain], use_tqdm=False)
assert len(rows) == 3, rows
for row in (rows[0], rows[2]):
    validate(json.loads(row['text']), SCHEMA)
    assert row['finish_reason'] == 'stop'
assert len(rows[1]['token_ids']) == 24
assert sum(structured_drafts) > 0, structured_drafts
assert not engine.grammar.pending and not engine.grammar.matchers
assert engine.scheduler.block_manager.used_count == 0
'''
    subprocess.run([sys.executable, '-c', script, model, draft], check=True, timeout=240)


def test_invalid_draft_leaves_committed_matcher_unchanged(matcher):
    from types import SimpleNamespace
    from nanovllm.engine.grammar import GrammarRequests

    grammar = GrammarRequests.__new__(GrammarRequests)
    grammar.matchers = {7: (None, matcher, 0)}
    seen = []

    def inspect_masks(logits, rows):
        for index, trial in rows:
            mask = xgr.allocate_token_bitmask(1, 4)
            trial.fill_next_token_bitmask(mask)
            seen.append((index, int(mask[0, 0]) & 0b1111))

    grammar._apply_rows = inspect_masks
    seq = SimpleNamespace(seq_id=7, completion_token_ids=[])
    # The valid 'a' advances the trial. A second 'a' is illegal at that position.
    grammar.apply_speculative_masks(None, [seq], torch.tensor([[0, 0, 2]]), [3])
    assert seen == [(0, 0b0001), (1, 0b0110)]
    assert grammar.matchers[7][2] == 0
    assert matcher.accept_token(0)
    assert matcher.accept_token(2)
