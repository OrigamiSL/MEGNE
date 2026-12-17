"""Mask-aware input adapters shared by the method-level comparison encoders.

The input is already expressed in the fold's fixed training-data sensor units.
Compaction retains observed values in their original order; it never resamples
sensor observations. A fixed-length tensor is a masked storage layout only.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def compact(sequence, age, valid, window=200, fixed_length=None):
    """Return chronological [B,T,C] values with left masked storage padding."""
    if sequence.ndim != 3 or age.ndim != 2 or valid.shape != age.shape:
        raise ValueError("Expected sequence[B,C,L], age[B,L], valid[B,L]")
    if sequence.shape[0] != age.shape[0] or sequence.shape[-1] != age.shape[-1]:
        raise ValueError("Input sequence and clock shapes disagree")
    if sequence.shape[1] != 10 or window < 1 or sequence.shape[-1] < 1:
        raise ValueError("Expected ten sensors and a nonempty tensor axis")
    valid = valid.bool()
    b, length = valid.shape
    positions = torch.arange(length, device=sequence.device).expand(b, -1)
    ordered = torch.where(valid, positions, -torch.ones_like(positions)).sort(-1).values
    take = min(length, window)
    ordered = ordered[:, -take:]
    if fixed_length is not None:
        if fixed_length < take:
            ordered = ordered[:, -fixed_length:]
        elif fixed_length > take:
            ordered = F.pad(ordered, (fixed_length-take, 0), value=-1)
    else:
        n = max(1, min(int(valid.sum(-1).max().item()), window))
        ordered = ordered[:, -n:]
    mask = ordered >= 0
    indices = ordered.clamp_min(0)
    x = sequence.transpose(1, 2).gather(1, indices[..., None].expand(-1, -1, 10))
    t = age.gather(1, indices)
    x = torch.where(mask[..., None], x, torch.zeros_like(x))
    t = torch.where(mask, t, torch.zeros_like(t))
    return x, t, mask


def instance_normalize(x, valid, eps=1e-5):
    """Per-sensor temporal normalization; masked positions enter neither moment."""
    count = valid.sum(-1, keepdim=True).clamp_min(1).to(x.dtype)[..., None]
    mean = (x * valid[..., None]).sum(1, keepdim=True) / count
    centered = torch.where(valid[..., None], x-mean, torch.zeros_like(x))
    std = (centered.square().sum(1, keepdim=True)/count + eps).sqrt()
    mean, std = mean.detach(), std.detach()
    normalized = torch.where(valid[..., None], (x-mean)/std, torch.zeros_like(x))
    return normalized, mean, std


def masked_mean(x, valid, dim=1):
    mask = valid.to(x.dtype)
    return (x*mask[..., None]).sum(dim)/mask.sum(dim, keepdim=True).clamp_min(1)


def moving_average(x, valid, kernel=5):
    """A local moving average with the observed support as denominator."""
    left = (kernel-1)//2
    right = kernel-1-left
    numerator = F.avg_pool1d(F.pad((x*valid[..., None]).transpose(1, 2),
                                  (left, right)), kernel, stride=1)
    denominator = F.avg_pool1d(F.pad(valid[:, None].to(x.dtype), (left, right)),
                               kernel, stride=1)
    value = (numerator/denominator.clamp_min(torch.finfo(x.dtype).eps)).transpose(1, 2)
    return torch.where(valid[..., None], value, torch.zeros_like(value))


def average_downsample(x, valid, factor=2):
    numerator = F.avg_pool1d((x*valid[..., None]).transpose(1, 2), factor, factor)
    denominator = F.avg_pool1d(valid[:, None].to(x.dtype), factor, factor)
    mask = denominator[:, 0] > 0
    value = (numerator/denominator.clamp_min(torch.finfo(x.dtype).eps)).transpose(1, 2)
    return torch.where(mask[..., None], value, torch.zeros_like(value)), mask


def positional_encoding(length, width, device, dtype):
    position = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    frequency = torch.exp(torch.arange(0, width, 2, device=device).float()
                          * (-math.log(10000.)/width))
    result = torch.zeros(length, width, device=device, dtype=torch.float32)
    result[:, 0::2] = torch.sin(position*frequency)
    result[:, 1::2] = torch.cos(position*frequency[:result[:, 1::2].shape[1]])
    return result.to(dtype)


def zero_empty(feature, valid):
    return torch.where(valid.any(-1, keepdim=True), feature, torch.zeros_like(feature))


class BaseEncoder(nn.Module):
    """All baselines expose the same supervised feature interface."""
    def __init__(self, window=200, hidden=32, dropout=.1, **kwargs):
        super().__init__()
        # Explicit aliases ease use with the production factory's names.
        self.window = int(kwargs.pop("lookback", window))
        self.hidden = int(kwargs.pop("hidden_dim", hidden))
        kwargs.pop("num_sensors", None)
        if kwargs:
            raise TypeError("Unknown encoder arguments: "+", ".join(sorted(kwargs)))
        if self.window < 1 or self.hidden < 1:
            raise ValueError("Positive window and hidden width required")
        self.dropout = float(dropout)
        self.hidden_dim = self.hidden
