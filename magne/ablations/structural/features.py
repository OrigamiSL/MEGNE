"""Allowed patch information for structural distance comparisons.

Content routes retain standardized ordered samples or ordinal ranks only. Distribution routes
retain precisely their stated empirical coordinates, including in the Value
tokens; neither route can recover discarded inputs through a parallel branch.
"""
from __future__ import annotations

import copy
from fractions import Fraction

import torch
from torch import nn
from torch.nn import functional as F


CONTENT_VARIANTS = frozenset({"euclidean", "manhattan", "cosine", "volterra2", "only_d3"})
DISTRIBUTION_VARIANTS = frozenset({"wasserstein2", "only_d1", "only_d2"})


def patch_values(sequence, valid, patch_size, stride):
    if sequence.ndim != 3 or valid.shape != (sequence.shape[0], sequence.shape[-1]):
        raise ValueError("Expected sequence [B,V,T] and valid [B,T]")
    if sequence.shape[-1] < patch_size:
        raise ValueError("The window must contain at least one patch")
    dtype = torch.float64 if sequence.dtype == torch.float64 else torch.float32
    values = sequence.to(dtype).unfold(-1, patch_size, stride)
    mask = valid.to(torch.bool).unfold(-1, patch_size, stride)[:, None]
    return values, mask


def masked_moments(values, mask):
    count = mask.sum(-1)
    denominator = count.clamp_min(1).to(values.dtype)
    clean = torch.where(mask, values, torch.zeros_like(values))
    # Subtract an observed anchor before summation.  Directly summing equal
    # float32 values can round their mean away from that very same value and
    # create a spurious nonzero variance.  Constant patches now produce exact
    # zero offsets/variance without introducing a numerical threshold.
    first = mask.to(torch.long).argmax(-1, keepdim=True)
    first = first.expand(*clean.shape[:-1], 1)
    anchor = clean.gather(-1, first).squeeze(-1)
    offsets = torch.where(mask, values - anchor[..., None], torch.zeros_like(values))
    offset_mean = offsets.sum(-1) / denominator
    mean = anchor + offset_mean
    centered = torch.where(mask, offsets - offset_mean[..., None], torch.zeros_like(values))
    variance = centered.square().sum(-1) / denominator
    # A constant/empty patch has an exact zero scale and a finite derivative.
    positive = variance > 0
    safe = torch.where(positive, variance, torch.ones_like(variance))
    sigma = safe.sqrt() * positive.to(values.dtype)
    return mean, sigma, centered


def standardized_patch_values(sequence, valid, patch_size, stride):
    values, mask = patch_values(sequence, valid, patch_size, stride)
    return _standardized_values(values, mask), mask


def _standardized_values(values, mask):
    _, sigma, centered = masked_moments(values, mask)
    denominator = torch.where(sigma > 0, sigma, torch.ones_like(sigma))
    return centered / denominator[..., None]


def ordinal_patch_values(sequence, valid, patch_size, stride):
    """Average ranks in time order; ties and masked samples are explicit."""
    values, mask = patch_values(sequence, valid, patch_size, stride)
    pair_valid = mask[..., :, None] & mask[..., None, :]
    less = (values[..., :, None] > values[..., None, :]) & pair_valid
    equal = (values[..., :, None] == values[..., None, :]) & pair_valid
    ranks = less.sum(-1).to(values.dtype) + .5 * (equal.sum(-1).to(values.dtype) + 1.)
    ranks = torch.where(mask, ranks, torch.zeros_like(ranks))
    return _standardized_values(ranks, mask), mask


class CommonQuantileCoordinates(nn.Module):
    """Exact finite Hilbert coordinates for all empirical patch lengths."""
    def __init__(self, patch_size):
        super().__init__()
        edges = sorted({Fraction(k, n) for n in range(1, patch_size + 1) for k in range(n + 1)})
        midpoints = [float((a + b) / 2) for a, b in zip(edges[:-1], edges[1:])]
        widths = [float(b - a) for a, b in zip(edges[:-1], edges[1:])]
        self.register_buffer("midpoints", torch.tensor(midpoints, dtype=torch.float64), persistent=False)
        self.register_buffer("sqrt_widths", torch.tensor(widths, dtype=torch.float64).sqrt(), persistent=False)
        self.feature_dim = len(midpoints)

    def forward(self, values, mask):
        counts = mask[:, 0].sum(-1)
        ordered = values.masked_fill(~mask, float("inf")).sort(-1).values
        indices = (counts.clamp_min(1)[..., None] * self.midpoints).long()
        indices = indices[:, None].expand(-1, values.shape[1], -1, -1)
        quantiles = ordered.gather(-1, indices)
        present = counts[:, None, :, None] > 0
        quantiles = torch.where(present, quantiles, torch.zeros_like(quantiles))
        return quantiles * self.sqrt_widths.to(values.dtype)


class EmpiricalPatchFeatures(nn.Module):
    """Return [B,V,P,F] containing only one permitted distribution input."""
    def __init__(self, variant, patch_size, stride):
        super().__init__()
        if variant not in DISTRIBUTION_VARIANTS:
            raise ValueError(f"Not a distribution variant: {variant}")
        self.variant, self.patch_size, self.stride = variant, patch_size, stride
        self.quantiles = None if variant == "only_d1" else CommonQuantileCoordinates(patch_size)
        self.feature_dim = 2 if self.quantiles is None else self.quantiles.feature_dim

    def forward(self, sequence, valid):
        with torch.autocast(device_type=sequence.device.type, enabled=False):
            if self.variant == "only_d2":
                values, mask = standardized_patch_values(sequence, valid, self.patch_size, self.stride)
            else:
                values, mask = patch_values(sequence, valid, self.patch_size, self.stride)
            if self.variant == "only_d1":
                mean, sigma, _ = masked_moments(values, mask)
                return torch.stack([mean, sigma], -1)
            return self.quantiles(values, mask)


class NormalizedContentPatchEmbedding(nn.Module):
    """Copied ordered convolution applied only after masked patch standardization."""
    def __init__(self, original, patch_size, stride, ordinal=False):
        super().__init__()
        convolution = getattr(original, "convolution", original)
        if not isinstance(convolution, nn.Conv2d) or convolution.kernel_size != (1, patch_size):
            raise ValueError("Expected the retained sensor-wise temporal convolution")
        self.convolution = copy.deepcopy(convolution)
        self.patch_size, self.stride = patch_size, stride
        self.ordinal = bool(ordinal)
        self.valid = None

    def encode(self, sequence, valid):
        with torch.autocast(device_type=sequence.device.type, enabled=False):
            transform = ordinal_patch_values if self.ordinal else standardized_patch_values
            normalized, mask = transform(sequence, valid, self.patch_size, self.stride)
        tokens = F.linear(normalized, self.convolution.weight.flatten(1), self.convolution.bias)
        present = mask.any(-1)[..., None].to(tokens.dtype)
        return tokens * present, None

    def forward(self, values):
        if self.valid is None:
            raise ValueError("Patch validity is required")
        tokens, _ = self.encode(values[:, 0], self.valid)
        return tokens.permute(0, 3, 1, 2)


class DistributionPatchEmbedding(nn.Module):
    """A genuine F-to-hidden layer whose inputs contain no ordered samples."""
    def __init__(self, variant, patch_size, stride, hidden_dim):
        super().__init__()
        self.features = EmpiricalPatchFeatures(variant, patch_size, stride)
        self.projection = nn.Linear(self.features.feature_dim, hidden_dim)
        self.patch_size, self.stride = patch_size, stride
        self.valid = None

    def encode(self, sequence, valid):
        features = self.features(sequence, valid)
        tokens = self.projection(features)
        present = valid.unfold(-1, self.patch_size, self.stride).any(-1)[:, None, :, None]
        return tokens * present.to(tokens.dtype), features

    def forward(self, values):
        if self.valid is None:
            raise ValueError("Patch validity is required")
        tokens, _ = self.encode(values[:, 0], self.valid)
        return tokens.permute(0, 3, 1, 2)
