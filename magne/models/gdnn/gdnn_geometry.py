"""GDNN empirical quantile coordinates and the common-feature geometric kernel."""
from dataclasses import dataclass
from fractions import Fraction
import math

import torch
from torch import nn


@dataclass
class PatchGeometry:
    mean: torch.Tensor
    sigma: torch.Tensor
    descriptor: torch.Tensor
    moment_distance: torch.Tensor
    mean_inner: torch.Tensor
    sigma_inner: torch.Tensor
    quantile_inner: torch.Tensor
    energy: torch.Tensor
    centered_quantiles: torch.Tensor


class QuantileStatistics(nn.Module):
    """Sort only raw valid observations; integrate step quantiles exactly."""
    def __init__(self, patch_size=10, stride=5, epsilon=1e-5):
        super().__init__()
        self.patch_size, self.stride, self.epsilon = patch_size, stride, epsilon
        edges = sorted({Fraction(k, n) for n in range(1, patch_size+1) for k in range(n+1)})
        mids = [float((a+b)/2) for a, b in zip(edges[:-1], edges[1:])]
        widths = [float(b-a) for a, b in zip(edges[:-1], edges[1:])]
        # Store float64 constants so double-precision theorem checks are honest.
        self.register_buffer("midpoints", torch.tensor(mids, dtype=torch.float64), persistent=False)
        self.register_buffer("sqrt_widths", torch.tensor(widths, dtype=torch.float64).sqrt(), persistent=False)

    def forward(self, sequence, valid):
        with torch.autocast(device_type=sequence.device.type, enabled=False):
            dtype = torch.float64 if sequence.dtype == torch.float64 else torch.float32
            x = sequence.to(dtype).unfold(2, self.patch_size, self.stride)
            mask = valid.unfold(1, self.patch_size, self.stride)
            counts = mask.sum(-1)
            present = counts > 0
            weights = mask[:, None].to(dtype)
            denominator = counts.clamp_min(1)[:, None].to(dtype)
            mean = (x*weights).sum(-1)/denominator
            centered = (x-mean[..., None])*weights
            variance = centered.square().sum(-1)/denominator
            sigma = (variance+self.epsilon).sqrt()*present[:, None]
            ordered = x.masked_fill(~mask[:, None], float("inf")).sort(-1).values
            index = (counts.clamp_min(1)[..., None]*self.midpoints).long()
            index = index[:, None].expand(-1, x.shape[1], -1, -1)
            quantiles = ordered.gather(-1, index)
            quantiles = torch.where(present[:, None, :, None], quantiles, torch.zeros_like(quantiles))
            q = (quantiles-mean[..., None])*self.sqrt_widths.to(dtype)
            # [B,P,V*32] are exact common Hilbert coordinates for all lengths 1..10.
            q_flat = q.permute(0, 2, 1, 3).flatten(2)
            mean, sigma = mean.transpose(1, 2), sigma.transpose(1, 2)
            sensors = mean.shape[-1]
            mean_inner = mean@mean.transpose(-1, -2)/sensors
            sigma_inner = sigma@sigma.transpose(-1, -2)/sensors
            quantile_inner = q_flat@q_flat.transpose(-1, -2)/sensors
            quantile_inner = quantile_inner+self.epsilon*(present[:, :, None]&present[:, None, :])
            moment = ((mean[:, :, None]-mean[:, None, :]).square()
                      +(sigma[:, :, None]-sigma[:, None, :]).square()).mean(-1)
            descriptor = torch.cat([mean, sigma], -1)/math.sqrt(2*sensors)
            energy = (mean.square()+sigma.square()).mean(-1)
            return PatchGeometry(mean, sigma, descriptor, moment, mean_inner,
                                 sigma_inner, quantile_inner, energy, q)


class GDNNGeometry(nn.Module):
    """Shared Q/K and rank-eight completion, read through -beta*distance."""
    def __init__(self, hidden, heads, sensors, rank=8, beta=.5):
        super().__init__()
        if beta <= 0:
            raise ValueError("beta must be positive")
        self.heads, self.head_dim, self.rank = heads, hidden//heads, rank
        self.beta = float(beta)
        self.content = nn.Linear(hidden, hidden)
        self.statistics = nn.Linear(2*sensors, heads*rank, bias=False)
        self.age = nn.Linear(1, heads*rank, bias=False)
        self.cross_gate = nn.Parameter(torch.zeros(heads))

    def initialize_from(self, original, pooling=False):
        """Reuse original draws; the matching Q map becomes the shared map."""
        width = self.content.out_features
        with torch.no_grad():
            if pooling:
                self.content.load_state_dict(original.query.state_dict())
            else:
                self.content.weight.copy_(original.qkv.weight[:width])
                self.content.bias.copy_(original.qkv.bias[:width])
            self.statistics.load_state_dict(original.distribution_cross.state_dict())
            self.cross_gate.copy_(original.cross_gate)
            # The symmetric delta-age component of the old unnormalized cross.
            old = original.absolute_cross.weight
            self.age.weight.copy_((old[:, 1]+.5*(old[:, 2]-old[:, 0]))[:, None])

    def forward(self, tokens, ages, valid, patches, query_index=None, diagnostics=False):
        batch, variables, count, hidden = tokens.shape
        content = self.content(tokens).reshape(batch, variables, count, self.heads, self.head_dim)
        stat = self.statistics(patches.descriptor).reshape(batch, count, self.heads, self.rank)
        time = self.age(ages[..., None]).reshape(batch, count, self.heads, self.rank)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            dtype = patches.mean.dtype
            content = content.to(dtype).permute(0, 1, 3, 2, 4)/(self.head_dim**.25)
            joint = stat.to(dtype)+torch.tanh(self.cross_gate.to(dtype))[None, None, :, None]*time.to(dtype)
            joint = joint.permute(0, 2, 1, 3)[:, None].expand(-1, variables, -1, -1, -1)
            r = torch.cat([content, joint], -1)
            norm = (1+r.square().sum(-1)).sqrt()
            if query_index is None:
                rq, nq = r, norm
                moment, s, q, m = (patches.moment_distance, patches.sigma_inner,
                                   patches.quantile_inner, patches.mean_inner)
            else:
                rows = torch.arange(batch, device=tokens.device)
                rq = r[rows, :, :, query_index][:, :, :, None, :]
                nq = norm[rows, :, :, query_index][:, :, :, None]
                moment, s, q, m = [tensor[rows, query_index][:, None, :]
                                  for tensor in (patches.moment_distance, patches.sigma_inner,
                                                 patches.quantile_inner, patches.mean_inner)]
            matching = rq@r.transpose(-1, -2)
            normalized = (q[:, None, None]+s[:, None, None]*matching)/(nq[..., None]*norm[..., None, :])
            shape = 2*(s[:, None, None]-normalized)
            # Only remove roundoff below the exact nonnegative shape term.
            distance = moment[:, None, None]+shape.clamp_min(0.)
            score = -self.beta*distance
            if diagnostics:
                return score, {"distance": distance, "shape": shape,
                               "moment": moment[:, None, None], "matching": matching,
                               "norm": norm, "r": r,
                               "inner": m[:, None, None]+normalized}
            return score
