"""Mean Manhattan distance on the supplied coordinates."""
import torch


def mean_manhattan(query, key):
    return torch.cdist(query, key, p=1) / query.shape[-1]
