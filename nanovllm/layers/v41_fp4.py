"""MXFP4 E2M1 packing and a portable weight decode reference."""
import torch


E2M1 = (0., .5, 1., 1.5, 2., 3., 4., 6.)


def pack_fp4(weight):
    if weight.size(-1) % 32:
        raise ValueError('MXFP4 weight width must be a multiple of 32')
    blocks = weight.float().unflatten(-1, (-1, 32))
    peak = blocks.abs().amax(dim=-1, keepdim=True)
    exponent = torch.where(peak > 0, (peak / 6).log2().ceil(), 0.).clamp(-127, 127)
    normalized = blocks.abs() / exponent.exp2()
    values = weight.new_tensor(E2M1, dtype=torch.float32)
    distance = (normalized[..., None] - values).abs()
    # Round midpoint ties to even in the E2M1 encoding.
    nearest_even = (distance == distance.amin(-1, keepdim=True)) & (torch.arange(8, device=weight.device) % 2 == 0)
    magnitude = torch.where(nearest_even.any(-1), nearest_even.long().argmax(-1), distance.argmin(-1)).to(torch.uint8)
    code = magnitude | (blocks.signbit().to(torch.uint8) << 3)
    packed = (code[..., ::2] | (code[..., 1::2] << 4)).flatten(-2)
    return packed, (exponent.squeeze(-1) + 127).to(torch.uint8)


def unpack_fp4(packed, scales):
    code = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    magnitudes = torch.tensor(E2M1, dtype=torch.float32, device=packed.device)[(code & 7).long()]
    signed = torch.where(code & 8 != 0, -magnitudes, magnitudes)
    return (signed.unflatten(-1, (-1, 32)) * (scales.float()[..., None] - 127).exp2()).flatten(-2).bfloat16()
