"""Attention modules with entire disallowed feature pathways removed."""
import copy

import torch
from torch import nn

from .kernels import (ContentKernel, DistributionKernel,
                      CONTENT_VARIANTS, DISTRIBUTION_VARIANTS)


def check_exposure(exposure):
    if exposure.shape[-1]:
        raise ValueError('Structural ablations expect exposure_dim=0')


def allowed_pairs(valid, causal):
    count = valid.shape[-1]
    allowed = valid[:, None, :].expand(-1, count, -1)
    if causal:
        allowed = allowed & torch.ones(count, count, dtype=torch.bool, device=valid.device).tril()[None]
    diagonal = torch.eye(count, dtype=torch.bool, device=valid.device)[None]
    return allowed | ((~valid)[:, :, None] & diagonal)


class StructuralAttention(nn.Module):
    def __init__(self, original, variant):
        super().__init__()
        self.heads, self.head_dim = original.heads, original.head_dim
        self.variant = variant
        self.causal = variant in CONTENT_VARIANTS
        if self.causal:
            self.kernel = ContentKernel(original.kernel.content, self.heads, variant, original.kernel.beta)
        else:
            self.kernel = DistributionKernel(self.heads, variant, original.kernel.beta)
        self.value = copy.deepcopy(original.value)
        self.output = copy.deepcopy(original.output)
        self.attention_dropout = copy.deepcopy(original.attention_dropout)

    def forward(self, tokens, ages, exposure, valid, features=None):
        check_exposure(exposure)
        batch, variables, count, width = tokens.shape
        score = self.kernel(tokens, ages, valid, features)
        score = score.masked_fill(~allowed_pairs(valid, self.causal)[:, None, None], torch.finfo(score.dtype).min)
        weights = self.attention_dropout(score.softmax(-1))
        values = self.value(tokens).reshape(batch, variables, count, self.heads, self.head_dim)
        values = values.permute(0, 1, 3, 2, 4)
        attended = (weights.to(values.dtype) @ values).permute(0, 1, 3, 2, 4).reshape(batch, variables, count, width)
        attended = attended * valid[:, None, :, None].to(attended.dtype)
        return self.output(attended)


class ContentPooling(nn.Module):
    def __init__(self, original, variant):
        super().__init__()
        self.heads, self.head_dim = original.heads, original.head_dim
        self.variant = variant
        self.kernel = ContentKernel(original.kernel.content, self.heads, variant, original.kernel.beta)
        self.value = copy.deepcopy(original.value)
        self.output = copy.deepcopy(original.output)
        self.attention_dropout = copy.deepcopy(original.attention_dropout)

    def forward(self, tokens, ages, exposure, valid, features=None):
        check_exposure(exposure)
        batch, variables, count, width = tokens.shape
        positions = torch.arange(count, device=tokens.device)[None]
        current = positions.masked_fill(~valid, -1).max(-1).values
        if bool((current < 0).any()):
            raise ValueError('Every pooling input must contain a valid patch')
        score = self.kernel(tokens, ages, valid, features, current).squeeze(-2)
        score = score.masked_fill(~valid[:, None, None], torch.finfo(score.dtype).min)
        weights = self.attention_dropout(score.softmax(-1))
        values = self.value(tokens).reshape(batch, variables, count, self.heads, self.head_dim)
        pooled = torch.einsum('bvhp,bvphd->bvhd', weights.to(values.dtype), values)
        return self.output(pooled.reshape(batch, variables, width)).mean(1)


class DistributionMeanPooling(nn.Module):
    """No query, no kernel and no chronological endpoint in this readout."""
    def __init__(self, original, variant):
        super().__init__()
        self.variant = variant
        self.beta = float(original.kernel.beta)
        self.value = copy.deepcopy(original.value)
        self.output = copy.deepcopy(original.output)

    def forward(self, tokens, ages, exposure, valid, features=None):
        check_exposure(exposure)
        if bool((valid.sum(-1) == 0).any()):
            raise ValueError('Every pooling input must contain a valid patch')
        values = self.value(tokens)
        mask = valid[:, None, :, None].to(values.dtype)
        pooled = (values * mask).sum(2) / valid.sum(-1)[:, None, None].to(values.dtype)
        return self.output(pooled).mean(1)


def build_attention(original, variant):
    if variant not in CONTENT_VARIANTS | DISTRIBUTION_VARIANTS:
        raise ValueError(f'Unknown structural attention variant: {variant}')
    return StructuralAttention(original, variant)


def build_pooling(original, variant):
    if variant in CONTENT_VARIANTS:
        return ContentPooling(original, variant)
    if variant in DISTRIBUTION_VARIANTS:
        return DistributionMeanPooling(original, variant)
    raise ValueError(f'Unknown structural pooling variant: {variant}')
