import json

import pytest
import torch

from nanovllm.layers.v41_fp4 import E2M1, pack_fp4, unpack_fp4


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_fp4_codec_and_expert_weight_storage():
    torch.manual_seed(49)
    values = torch.tensor(E2M1, device='cuda', dtype=torch.bfloat16)
    exact = torch.cat((values, -values, values, -values))[None]
    packed, scales = pack_fp4(exact)
    torch.testing.assert_close(unpack_fp4(packed, scales), exact, rtol=0, atol=0)
    assert packed[0, 0].item() == 16
    weight = torch.randn(8, 128, 256, device='cuda', dtype=torch.bfloat16)
    packed, scales = pack_fp4(weight)
    recovered = unpack_fp4(packed, scales)
    relative = ((weight.float() - recovered.float()).norm() / weight.float().norm()).item()
    assert relative < .16
    size = packed.nbytes + scales.nbytes
    assert size == weight.numel() * 17 // 32
    print(json.dumps(dict(fp4_bytes=size, bf16_bytes=weight.nbytes, rel_rmse=relative)))
