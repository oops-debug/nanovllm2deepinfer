import json
from types import SimpleNamespace

import pytest
import torch

from nanovllm.models.deepseek_v2 import V2Attention
from nanovllm.utils.context import reset_context, set_context


def config():
    return SimpleNamespace(hidden_size=128, num_attention_heads=16, qk_nope_head_dim=128,
                           qk_rope_head_dim=64, v_head_dim=128, kv_lora_rank=512,
                           rms_norm_eps=1e-6, rope_theta=10000, rope_scaling=None)


def make_pair():
    cfg = config()
    expanded = V2Attention(cfg, 1024).cuda().bfloat16()
    compressed = V2Attention(cfg, 1024).cuda().bfloat16()
    compressed.load_state_dict(expanded.state_dict())
    expanded.attn.k_cache = torch.empty(3, 256, 16, 192, device='cuda', dtype=torch.bfloat16)
    expanded.attn.v_cache = torch.empty_like(expanded.attn.k_cache)
    compressed.use_latent = True
    compressed.latent_cache = torch.full((3, 256, 576), float('nan'), device='cuda', dtype=torch.bfloat16)
    return expanded, compressed


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA FlashAttention')
@torch.inference_mode()
def test_mla_prefill_prefix_decode_and_capacity():
    torch.manual_seed(31)
    expanded, compressed = make_pair()
    x = torch.randn(260, 128, device='cuda', dtype=torch.bfloat16)
    pos = torch.arange(len(x), device='cuda')
    slots = torch.cat((pos[:256] + 512, pos[256:] - 256)).int()
    tables = torch.tensor([[2, 0]], device='cuda', dtype=torch.int32)

    def cu(n):
        return torch.tensor([0, n], device='cuda', dtype=torch.int32)

    results = {}
    try:
        set_context(True, cu(256), cu(256), 256, 256, slots[:256])
        pairs = [('prefill', expanded(x[:256], pos[:256]), compressed(x[:256], pos[:256]))]
        set_context(True, cu(3), cu(259), 3, 259, slots[256:259], block_tables=tables)
        pairs.append(('prefix', expanded(x[256:259], pos[256:259]), compressed(x[256:259], pos[256:259])))
        set_context(False, slot_mapping=slots[259:], context_lens=cu(260)[1:], block_tables=tables)
        pairs.append(('decode', expanded(x[259:], pos[259:]), compressed(x[259:], pos[259:])))
        for name, a, b in pairs:
            torch.testing.assert_close(a, b, rtol=.04, atol=.003)
            results[name] = (a.float() - b.float()).abs().max().item()
    finally:
        reset_context()
    assert expanded.attn.k_cache.element_size() == compressed.latent_cache.element_size() == 2
    result = {}
    for name, tensors in [('expanded', [expanded.attn.k_cache, expanded.attn.v_cache]),
                          ('latent', [compressed.latent_cache])]:
        bytes_per_token = sum(t[0, 0].nbytes for t in tensors) * 27
        page_bytes = bytes_per_token * 256
        blocks = (256 * 2**20) // page_bytes
        before = torch.cuda.memory_allocated()
        actual = torch.empty(blocks * page_bytes, device='cuda', dtype=torch.uint8)
        alloc = torch.cuda.memory_allocated() - before
        assert actual.nbytes <= 256 * 2**20 and alloc >= actual.nbytes
        result[name] = dict(bytes_per_token=bytes_per_token, blocks=blocks, tokens=blocks * 256, allocated_bytes=alloc)
        del actual
    assert result['latent']['tokens'] > 10 * result['expanded']['tokens']
    print(json.dumps(dict(capacity=result, max_abs=results)))
