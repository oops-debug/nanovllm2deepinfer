"""Fetch just the pinned layer-zero SWA tensors and run the A100 checkpoint smoke."""
import argparse
import json
import struct
from pathlib import Path
from urllib.request import Request, urlopen


REVISION = '08c8657f02291e11b6f6b63e0e16014f8e748518'
SHARD = (f'https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/{REVISION}/'
         'model-00003-of-00048.safetensors')
TENSORS = ('wkv.weight', 'wkv.scale', 'kv_norm.weight', 'attn_sink')


def read_span(start, stop):
    request = Request(f'{SHARD}?download=true&span={start}-{stop}', headers={'Range': f'bytes={start}-{stop - 1}'})
    with urlopen(request, timeout=45) as response:
        if response.status != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {start}-{stop-1}/'):
            raise RuntimeError('the source must return the exact requested byte range')
        data = response.read(stop - start + 1)
    if len(data) != stop - start:
        raise RuntimeError('incomplete safetensors span')
    return data


def fetch_subset(destination):
    size, = struct.unpack('<Q', read_span(0, 8))
    if not 0 < size < 2**24:
        raise ValueError('invalid safetensors header size')
    header = json.loads(read_span(8, 8 + size))
    result, output, offset = {}, bytearray(), 0
    for name in TENSORS:
        item = dict(header[f'layers.0.attn.{name}'])
        start, stop = item['data_offsets']
        if not 0 <= start < stop or stop - start > 32 * 2**20:
            raise ValueError(f'invalid tensor span for {name}')
        output.extend(read_span(8 + size + start, 8 + size + stop))
        if item['dtype'] == 'F8_E8M0':
            item['dtype'] = 'U8'  # Keep the scale bytes readable on PyTorch 2.6.
        item['data_offsets'] = [offset, offset + stop - start]
        result[name] = item
        offset += stop - start
    encoded = json.dumps(result, separators=(',', ':')).encode('utf-8')
    encoded += b' ' * (-len(encoded) % 8)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(struct.pack('<Q', len(encoded)) + encoded + output)


def checkpoint_smoke(path):
    import torch
    from safetensors import safe_open
    from nanovllm.layers.v41_swa import SWARing

    torch.manual_seed(412)
    with safe_open(path, framework='pt', device='cuda') as weights:
        w = weights.get_tensor('wkv.weight').float()
        scale = weights.get_tensor('wkv.scale').view(torch.uint8).float()
        expanded_scale = (scale - 127).exp2().repeat_interleave(32, 0).repeat_interleave(32, 1)
        w = (w * expanded_scale).bfloat16()
        norm_weight = weights.get_tensor('kv_norm.weight')
        sink = weights.get_tensor('attn_sink')[:4]
    inputs = torch.randn(190, w.size(1), dtype=torch.bfloat16, device='cuda')
    kv = torch.nn.functional.linear(inputs, w).float()
    kv = ((kv * torch.rsqrt(kv.square().mean(dim=-1, keepdim=True) + 1e-20)).bfloat16() * norm_weight)
    q = torch.randn(190, 4, kv.size(-1), dtype=torch.bfloat16, device='cuda')
    ring = SWARing(kv.new_zeros((2, 134, kv.size(-1))), 128, 6)
    logits = torch.einsum('thd,kd->thk', q.float(), kv.float()) / kv.size(-1)**.5
    positions = torch.arange(len(kv), device=kv.device)
    rel = positions[:, None] - positions
    logits.masked_fill_(~((rel >= 0) & (rel < 128))[:, None], -torch.inf)
    probs = torch.cat((logits, sink.expand(len(q), -1)[..., None]), dim=-1).softmax(-1)[..., :-1]
    expected = torch.einsum('thk,kd->thd', probs, kv.float()).bfloat16()
    actual = torch.cat([ring.attend(1, a, q[a:b], kv[a:b], sink, kv.size(-1)**-.5) for a, b in [(0, 150), (150, 190)]])
    torch.testing.assert_close(actual, expected, atol=.005, rtol=.015)
    return dict(revision=REVISION, subset_bytes=path.stat().st_size, query_rows=len(q),
                max_abs=(actual.float() - expected.float()).abs().max().item(), gpu=torch.cuda.get_device_name())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subset', type=Path, required=True)
    parser.add_argument('--fetch', action='store_true')
    args = parser.parse_args()
    if args.fetch:
        fetch_subset(args.subset)
    else:
        print(json.dumps(checkpoint_smoke(args.subset)))


if __name__ == '__main__':
    main()
