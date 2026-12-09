import json

import pytest
import torch

from nanovllm.layers.v41_swa import SWARing


def dense_window(q, kv, start, sink, window):
    qpos = torch.arange(start, start + len(q), device=q.device)
    kpos = torch.arange(len(kv), device=q.device)
    distance = qpos[:, None] - kpos
    logits = torch.einsum('thd,kd->thk', q.float(), kv.float()) * .125
    logits.masked_fill_(~((distance >= 0) & (distance < window))[:, None], -torch.inf)
    probs = torch.cat((logits, sink.expand(len(q), -1)[..., None]), -1).softmax(-1)[..., :-1]
    return torch.einsum('thk,kd->thd', probs, kv.float()).to(q.dtype)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_ring_wrap_chunk_and_reject_all():
    torch.manual_seed(42)
    device = 'cuda'
    q = torch.randn(356, 4, 64, device=device, dtype=torch.bfloat16)
    kv = torch.randn(356, 64, device=device, dtype=torch.bfloat16)
    sink = torch.tensor([-2., 0., 1., 4.], device=device)
    storage = torch.zeros(3, 134, 64, device=device, dtype=torch.bfloat16)
    ring = SWARing(storage, 128, 6)
    errors = []
    for start, stop in [(0, 25), (25, 185), (185, 348)]:
        actual = ring.attend(1, start, q[start:stop], kv[start:stop], sink, .125)
        expected = dense_window(q[start:stop], kv[:stop], start, sink, 128)
        torch.testing.assert_close(actual, expected, atol=.004, rtol=.012)
        errors.append((actual.float() - expected.float()).abs().max().item())
    speculative = torch.randn_like(kv[348:354])
    ring.attend(1, 348, q[348:354], speculative, sink, .125)
    corrected = ring.attend(1, 348, q[348:356], kv[348:356], sink, .125)
    expected = dense_window(q[348:356], kv, 348, sink, 128)
    torch.testing.assert_close(corrected, expected, atol=.004, rtol=.012)
    assert storage[0].count_nonzero() == storage[2].count_nonzero() == 0
    errors.append((corrected.float() - expected.float()).abs().max().item())
    full = torch.empty(131072, 528, device=device, dtype=torch.uint8)
    ring_bytes = torch.empty(134, 528, device=device, dtype=torch.uint8)
    print(json.dumps(dict(dense_bytes=full.nbytes, ring_bytes=ring_bytes.nbytes, max_abs=errors)))
