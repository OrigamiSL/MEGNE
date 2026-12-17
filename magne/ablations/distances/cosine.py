"""Cosine dissimilarity with a finite, explicit zero-vector convention."""
import torch


def cosine_distance(query, key):
    q2 = query.square().sum(-1)[..., None]
    k2 = key.square().sum(-1)[..., None, :]
    epsilon = torch.finfo(query.dtype).eps
    denominator = (q2 * k2).clamp_min(epsilon ** 2).sqrt()
    value = 1 - ((query @ key.transpose(-1, -2)) / denominator).clamp(-1., 1.)
    return torch.where((q2 == 0) & (k2 == 0), torch.zeros_like(value), value)
