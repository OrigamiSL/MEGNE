"""Statistically isolated kernels with no retained mixed GDNN geometry."""
import copy
import math

import torch
from torch import nn

from ..distances import (squared_euclidean, mean_manhattan, cosine_distance,
                         squared_feature_distance, volterra_distance,
                         normalized_content_distance)

CONTENT_VARIANTS = frozenset(['euclidean', 'manhattan', 'cosine', 'volterra2', 'only_d3'])
DISTRIBUTION_VARIANTS = frozenset(['wasserstein2', 'only_d1', 'only_d2'])
CONTENT_DISTANCES = {'euclidean': squared_euclidean, 'manhattan': mean_manhattan,
                     'cosine': cosine_distance, 'volterra2': volterra_distance,
                     'only_d3': normalized_content_distance}


def query_rows(values, query_index):
    if query_index is None:
        return values
    rows = torch.arange(values.shape[0], device=values.device)
    return values[rows, :, :, query_index][:, :, :, None, :]


class ContentKernel(nn.Module):
    """Pure copied content projection; no statistic, age, or quantile modules."""
    def __init__(self, projection, heads, variant, beta=.5):
        super().__init__()
        if variant not in CONTENT_VARIANTS:
            raise ValueError(f'Not a content variant: {variant}')
        self.content = copy.deepcopy(projection)
        self.heads = int(heads)
        self.head_dim = projection.out_features // self.heads
        self.variant, self.beta = variant, float(beta)

    def forward(self, tokens, ages, valid, features=None, query_index=None, diagnostics=False):
        batch, variables, count, _ = tokens.shape
        projected = self.content(tokens).reshape(batch, variables, count, self.heads, self.head_dim)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            dtype = torch.float64 if projected.dtype == torch.float64 else torch.float32
            c = projected.to(dtype).permute(0, 1, 3, 2, 4) / self.head_dim ** .25
            query = query_rows(c, query_index)
            distance = CONTENT_DISTANCES[self.variant](query, c).clamp_min(0.)
            score = -self.beta * distance
        if diagnostics:
            return score, {'distance': distance, 'variant': self.variant, 'content': c}
        return score


class DistributionKernel(nn.Module):
    """Parameter-free average sensor distance on the allowed feature coordinates."""
    def __init__(self, heads, variant, beta=.5):
        super().__init__()
        if variant not in DISTRIBUTION_VARIANTS:
            raise ValueError(f'Not a distribution variant: {variant}')
        self.heads, self.variant, self.beta = int(heads), variant, float(beta)

    def forward(self, tokens, ages, valid, features=None, query_index=None, diagnostics=False):
        if not isinstance(features, torch.Tensor) or features.ndim != 4:
            raise ValueError('Distribution variants require feature coordinates [B,V,P,F]')
        batch, variables, count, _ = features.shape
        if tuple(tokens.shape[:3]) != (batch, variables, count):
            raise ValueError('Token and distribution feature shapes disagree')
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            dtype = torch.float64 if features.dtype == torch.float64 else torch.float32
            coordinates = features.to(dtype).permute(0, 2, 1, 3).flatten(2) / math.sqrt(variables)
            coordinates = coordinates[:, None, None]
            query = query_rows(coordinates, query_index)
            distance = squared_feature_distance(query, coordinates)
            distance = distance.expand(-1, variables, self.heads, -1, -1)
            score = -self.beta * distance
        if diagnostics:
            return score, {'distance': distance, 'variant': self.variant}
        return score
