"""Verify a vision-only worker against an inline encoder with fixed images."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter


def load_encoder(model):
    import torch
    from transformers import ViTModel

    return ViTModel.from_pretrained(model, use_safetensors=True, add_pooling_layer=False,
                                    local_files_only=True).eval().to(device='cuda', dtype=torch.bfloat16)


def encode(encoder, images):
    import torch

    with torch.inference_mode():
        tensor = torch.from_numpy(images).to(device='cuda', dtype=torch.bfloat16)
        return encoder(pixel_values=tensor).last_hidden_state.float().cpu().numpy()


def serve(model, connection):
    try:
        encoder = load_encoder(model)
        connection.send(('ready', sum(p.numel() for p in encoder.parameters())))
        while (images := connection.recv()) is not None:
            connection.send(('encoded', encode(encoder, images)))
    finally:
        connection.close()


def receive(connection):
    if not connection.poll(90):
        raise TimeoutError('vision worker did not respond')
    return connection.recv()


def main():
    import numpy as np
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    ctx = mp.get_context('spawn')
    parent, child = ctx.Pipe()
    process = ctx.Process(target=serve, args=(args.model, child))
    process.start()
    child.close()
    try:
        status, params = receive(parent)
        assert status == 'ready'
        encoder = load_encoder(args.model)
        rng = np.random.default_rng(6400)
        test_batches = []
        for count in (1, 4, 8):
            images = rng.integers(0, 256, size=(count, 3, 224, 224), dtype=np.uint8)
            images = images.astype(np.float32) / 127.5 - 1
            direct = encode(encoder, images)
            start = perf_counter()
            parent.send(images)
            status, result = receive(parent)
            assert status == 'encoded'
            np.testing.assert_array_equal(direct, result)
            test_batches.append(dict(images=count, shape=result.shape, bytes=result.nbytes,
                                     max_abs=0., roundtrip_ms=(perf_counter()-start)*1000))
        parent.send(None)
        process.join(30)
        if process.exitcode != 0:
            raise RuntimeError(f'vision worker exited with {process.exitcode}')
    finally:
        parent.close()
        if process.is_alive():
            process.terminate()
            process.join()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(parameters=params, gpu=torch.cuda.get_device_name(),
                                          batches=test_batches), indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
