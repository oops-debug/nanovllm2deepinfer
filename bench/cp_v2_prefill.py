"""Measure full V2-Lite prompt-to-first-token latency with mirrored query shards."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
import torch.distributed as dist
from flash_attn import flash_attn_func

from bench.cp_attention import launch_gather, mirror_order
from nanovllm.models.deepseek_v2 import V2ForCausalLM
from nanovllm.utils.loader import load_model


def prefill(model, ids, order, reverse, rank):
    size, rows = order.shape
    positions = order[rank]
    hidden = model.model.embed_tokens(ids[positions])
    half = rows // 2
    for layer in model.model.layers:
        attn = layer.self_attn
        normalized = layer.input_layernorm(hidden)
        latent, rope = attn.kv_a_proj_with_mqa(normalized).split((attn.rank, attn.rope), -1)
        packed = torch.cat((attn.kv_a_layernorm(latent), attn.rotary(rope[:, None], positions)[:, 0]), -1)
        wait = launch_gather(packed) if size > 1 else None
        q, qr = attn.q_proj(normalized).view(rows, attn.heads, -1).split((attn.nope, attn.rope), -1)
        q = torch.cat((q, attn.rotary(qr, positions)), -1).contiguous()
        if wait is not None:
            packed = wait()[reverse]
        latent, rope = packed.split((attn.rank, attn.rope), -1)
        k, v = attn.expand(latent, rope[:, None])
        if size == 1:
            result = flash_attn_func(q[None], k[None], v[None], softmax_scale=attn.scale, causal=True)[0]
        else:
            result = torch.cat([
                flash_attn_func(q[None, i*half:(i+1)*half], k[None, :end], v[None, :end],
                                softmax_scale=attn.scale, causal=True)[0]
                for i, end in enumerate(((rank + 1)*half, (2*size - rank)*half))
            ])
        hidden = hidden + attn.o_proj(result[..., :attn.value].reshape(rows, -1))
        # Keep routed activations bounded in the 64K case.
        for block in hidden.split(2048):
            block.add_(layer.mlp(layer.post_attention_layernorm(block)))
    # Rank zero always owns the final mirrored position.
    if rank == 0:
        return model.lm_head.project(model.model.norm(hidden[-1:])).float()
    return None


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lengths', type=int, nargs='+', default=[2048, 65536])
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    dist.init_process_group('nccl', device_id=device)
    try:
        size = dist.get_world_size()
        if any(length <= 0 or length % (2*size) for length in args.lengths):
            raise ValueError('lengths must divide evenly into twice the number of ranks')
        config = SimpleNamespace(**json.loads((args.model/'config.json').read_text()))
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device(device):
                model = V2ForCausalLM(config, max(args.lengths), 'latent', replicated_head=True)
            load_model(model, args.model)
            model.configure_experts('grouped')
        finally:
            torch.set_default_dtype(previous)
        torch.cuda.empty_cache()
        generator = torch.Generator().manual_seed(5507)
        args.output.mkdir(parents=True, exist_ok=True)
        for length in args.lengths:
            ids = torch.randint(1, 10000, (length,), generator=generator).to(device)
            order = mirror_order(length, size, device)
            reverse = order.flatten().argsort()
            times = []
            for _ in range(3):
                dist.barrier()
                torch.cuda.synchronize()
                start = perf_counter()
                logits = prefill(model, ids, order, reverse, rank)
                first = logits.argmax(-1).item() if logits is not None else None
                torch.cuda.synchronize()
                times.append(perf_counter()-start)
            row = dict(rank=rank, size=size, prompt_tokens=length, seconds=times, first_token=first)
            if rank == 0:
                if args.reference is None:
                    torch.save(logits.cpu(), args.output/f'{length}-first.pt')
                else:
                    ref = torch.load(args.reference/f'{length}-first.pt', weights_only=True)
                    p, q = ref.log_softmax(-1), logits.cpu().log_softmax(-1)
                    row.update(kl=max(0., (p.exp()*(p-q)).sum().item()), reference_token=ref.argmax(-1).item())
            (args.output/f'{length}-rank-{rank}.json').write_text(json.dumps(row)+'\n')
            print(json.dumps(row), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
