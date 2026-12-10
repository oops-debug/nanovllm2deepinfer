"""Verify CP prefill + greedy multi-token decode continuation matches CP=1 on V2-Lite."""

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
from nanovllm.utils.context import reset_context, set_context
from nanovllm.utils.loader import load_model


@torch.inference_mode()
def cp_prefill_and_decode(model, ids, order, reverse, rank, kv_cache, steps=16):
    size, rows = order.shape
    positions = order[rank]
    hidden = model.model.embed_tokens(ids[positions])
    half = rows // 2
    for layer_idx, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        normalized = layer.input_layernorm(hidden)
        latent, rope = attn.kv_a_proj_with_mqa(normalized).split((attn.rank, attn.rope), -1)
        packed = torch.cat((attn.kv_a_layernorm(latent), attn.rotary(rope[:, None], positions)[:, 0]), -1)
        wait = launch_gather(packed) if size > 1 else None
        q, qr = attn.q_proj(normalized).view(rows, attn.heads, -1).split((attn.nope, attn.rope), -1)
        q = torch.cat((q, attn.rotary(qr, positions)), -1).contiguous()
        if wait is not None:
            packed = wait()[reverse]
        kv_cache[layer_idx].view(-1, attn.rank + attn.rope)[:len(ids)].copy_(packed[:len(ids)])
        latent, rope = packed.split((attn.rank, attn.rope), -1)
        k, v = attn.expand(latent, rope[:, None])
        if size == 1:
            result = flash_attn_func(q[None], k[None], v[None], softmax_scale=attn.scale, causal=True)[0]
        else:
            result = torch.cat([
                flash_attn_func(q[None, i * half:(i + 1) * half], k[None, :end], v[None, :end],
                                softmax_scale=attn.scale, causal=True)[0]
                for i, end in enumerate(((rank + 1) * half, (2 * size - rank) * half))
            ])
        hidden = hidden + attn.o_proj(result[..., :attn.value].reshape(rows, -1))
        for block in hidden.split(2048):
            block.add_(layer.mlp(layer.post_attention_layernorm(block)))

    # Broadcast the first generated token so follower mirrors the driver identically.
    if rank == 0:
        logits = model.lm_head.project(model.model.norm(hidden[-1:])).float()
        next_tok = logits.argmax(-1)
    else:
        next_tok = torch.empty(1, dtype=torch.long, device=ids.device)
    if size > 1:
        dist.broadcast(next_tok, src=0)
    generated = [next_tok.item()]
    for layer_idx, layer in enumerate(model.model.layers):
        layer.self_attn.latent_cache = kv_cache[layer_idx]
        layer.self_attn.use_latent = True

    table = torch.arange(kv_cache.size(1), dtype=torch.int32, device=ids.device)[None]
    torch.cuda.synchronize()
    decode_start = perf_counter()
    try:
        for step in range(steps - 1):
            pos = len(ids) + step
            slot = torch.tensor([pos], dtype=torch.int32, device=ids.device)
            ctx_len = torch.tensor([pos + 1], dtype=torch.int32, device=ids.device)
            set_context(False, slot_mapping=slot, context_lens=ctx_len, block_tables=table)
            out_hidden = model(next_tok, torch.tensor([pos], device=ids.device))
            if rank == 0:
                next_tok = model.lm_head.project(out_hidden).float().argmax(-1)
            if size > 1:
                dist.broadcast(next_tok, src=0)
            generated.append(next_tok.item())
    finally:
        reset_context()
    torch.cuda.synchronize()
    return generated, perf_counter() - decode_start


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--length', type=int, default=2048)
    parser.add_argument('--steps', type=int, default=16)
    parser.add_argument('--prompt', default='', help='optional text prompt; tiled/truncated to --length')
    args = parser.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    dist.init_process_group('nccl', device_id=device)
    try:
        size = dist.get_world_size()
        config = SimpleNamespace(**json.loads((args.model / 'config.json').read_text()))
        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device(device):
                model = V2ForCausalLM(config, args.length + args.steps + 16, 'latent', replicated_head=True)
            load_model(model, args.model)
            model.configure_experts('grouped')
        finally:
            torch.set_default_dtype(prev)
        page_size = 256
        pages = (args.length + args.steps + page_size - 1) // page_size
        kv_cache = torch.zeros(config.num_hidden_layers, pages, page_size,
                               config.kv_lora_rank + config.qk_rope_head_dim,
                               device=device, dtype=torch.bfloat16)
        if args.prompt:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(args.model)
            prompt_ids = tokenizer(args.prompt, return_tensors='pt').input_ids[0]
            repeats = (args.length + prompt_ids.numel() - 1) // prompt_ids.numel()
            ids = prompt_ids.repeat(repeats)[:args.length].to(device)
        else:
            generator = torch.Generator().manual_seed(5507)
            ids = torch.randint(1, 10000, (args.length,), generator=generator).to(device)
        if size == 1:
            order = torch.arange(args.length, device=device).view(1, -1)
            reverse = torch.arange(args.length, device=device)
        else:
            order = mirror_order(args.length, size, device)
            reverse = order.flatten().argsort()
        tokens, decode_s = cp_prefill_and_decode(model, ids, order, reverse, rank, kv_cache, steps=args.steps)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f'cp{size}-rank-{rank}.json').write_text(
            json.dumps(dict(rank=rank, size=size, length=args.length, prompt=args.prompt,
                            tokens=tokens, decode_s=decode_s)) + '\n'
        )
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
