"""Unfused reference for manifold-constrained hyper-connections."""
import torch


def sinkhorn(logits, iterations=20, eps=1e-6):
    if iterations < 1:
        raise ValueError('at least one Sinkhorn iteration is required')
    matrix = logits.float().softmax(dim=-1) + eps
    matrix = matrix / (matrix.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iterations - 1):
        matrix = matrix / (matrix.sum(dim=-1, keepdim=True) + eps)
        matrix = matrix / (matrix.sum(dim=-2, keepdim=True) + eps)
    return matrix


def pre_mix(residual, weights):
    return (residual.float() * weights.float()[..., None]).sum(dim=-2).to(residual.dtype)


def post_mix(residual, output, weights, matrix):
    mixed = torch.einsum('...st,...sh->...th', matrix.float(), residual.float())
    mixed = mixed + weights.float()[..., None] * output.float().unsqueeze(-2)
    return mixed.to(residual.dtype)
