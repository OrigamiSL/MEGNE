"""Non-stationary Transformer encoder adaptation (NeurIPS 2022).

Full instance stationarization, raw-series/statistics Projectors, and learned
tau/delta de-stationary attention are retained. Temporal tokens use the common
ten-record patch budget; the forecasting decoder is replaced by a feature head.
Sensor statistics are used only inside stationarization/Projectors, never as an
extra feature vector. There is no GDNN geometry or quantile branch.
Fixed native input units reproduce the official TRAIN StandardScaler before
window stationarization; they are fitted by create_model before GLS calibration.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .common import BaseEncoder, compact, instance_normalize, masked_mean, positional_encoding, zero_empty


def temperature_from_log(log_tau):
    """Keep the native exp graph unless its dtype cannot represent the result."""
    if not bool(torch.isfinite(log_tau).all()):
        raise FloatingPointError("Nonfinite NST log-temperature input")
    # The probe inherits the current autocast policy but consumes no random
    # numbers and has no autograd graph. All-finite calls execute the original
    # log_tau.exp() operation below, unchanged.
    with torch.no_grad():
        probe = log_tau.detach().exp()
        overflow = ~torch.isfinite(probe).all(-1)
    if not bool(overflow.any()):
        return log_tau.exp(), None
    # Never evaluate an overflowing native exp inside the autograd graph.
    # A placeholder is used only in rows routed to the separate FP64 core.
    tau = torch.ones_like(probe)
    ordinary = ~overflow
    if bool(ordinary.any()):
        tau[ordinary] = log_tau[ordinary].exp()
    return tau, overflow


def _log_domain_attention(q, k, v, key_valid, log_tau, delta, dropout, training):
    """Evaluate unrepresentable temperatures without forming their exponential.

    For gap=max_valid(QK)-QK, the equivalent logit is
    delta/sqrt(d)-exp(log_tau+log(gap)-log(d)/2). Zero gaps retain delta;
    penalties beyond the FP64 domain have zero representable probability.
    """
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v, log_tau, delta)):
        raise FloatingPointError(
            "NST log-domain evaluation is supported without autograd; "
            "this temperature requires gradients outside the FP64 arithmetic domain")
    safe_valid = key_valid.clone()
    safe_valid[:, -1] |= ~key_valid.any(-1)
    with torch.autocast(device_type=q.device.type, enabled=False):
        scores = torch.matmul(q.double(), k.double().transpose(-1, -2))
        if not bool(torch.isfinite(scores).all()) or not bool(torch.isfinite(delta).all()):
            raise FloatingPointError("Nonfinite NST log-domain QK or delta input")
        keep = safe_valid[:, None, None, :]
        maximum = scores.masked_fill(~keep, -float("inf")).amax(-1, keepdim=True)
        gap = torch.where(keep, maximum-scores, torch.zeros_like(scores))
        if not bool(torch.isfinite(gap).all()):
            raise FloatingPointError("NST QK gaps exceed the FP64 arithmetic domain")
        log_penalty = log_tau.double()[:, None, :, None]+gap.log()-.5*math.log(q.shape[-1])
        representable = log_penalty <= math.log(torch.finfo(torch.float64).max)
        penalty = torch.full_like(log_penalty, float("inf"))
        penalty[representable] = log_penalty[representable].exp()
        logits = delta.double()[:, None, None, :]/math.sqrt(q.shape[-1])-penalty
        logits = logits.masked_fill(~keep, -float("inf"))
        # At least one valid key has gap=0, penalty=0 and a finite delta.
        probabilities = torch.softmax(logits, dim=-1)
        if not bool(torch.isfinite(probabilities).all()):
            raise FloatingPointError("Nonfinite NST log-domain softmax probabilities")
        probabilities = F.dropout(probabilities, p=dropout, training=training)
        aggregate_dtype = torch.float64 if v.dtype == torch.float64 else torch.float32
        output = torch.matmul(probabilities.to(aggregate_dtype), v.to(aggregate_dtype))
    return output.to(v.dtype)


def _log_domain_rows(q, k, v, key_valid, log_tau, delta, dropout, training, failed):
    """Keep representable wide rows on their existing implementation."""
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v, log_tau, delta)):
        raise FloatingPointError(
            "NST log-domain evaluation is supported without autograd; "
            "this temperature requires gradients outside the FP64 arithmetic domain")
    output = v.new_empty((*q.shape[:-1], v.shape[-1]))
    ordinary = ~failed
    if bool(ordinary.any()):
        output[ordinary] = _wide_temperature_attention(q[ordinary], k[ordinary], v[ordinary],
            key_valid[ordinary], log_tau[ordinary], delta[ordinary], dropout, training)
    output[failed] = _log_domain_attention(q[failed], k[failed], v[failed],
        key_valid[failed], log_tau[failed], delta[failed], dropout, training)
    return output


def _wide_temperature_attention(q, k, v, key_valid, log_tau, delta, dropout, training):
    """Same softmax with QK centering and FP64 only for overflowing rows.

    Subtracting tau*max(QK) from every valid-key logit leaves softmax invariant.
    Centering QK *before* the large multiplication also preserves delta between
    tied maximum keys. Unrepresentable rows use log-domain evaluation without
    autograd; the existing finite FP64 computation and its gradients stay intact.
    """
    safe_valid = key_valid.clone()
    safe_valid[:, -1] |= ~key_valid.any(-1)
    with torch.autocast(device_type=q.device.type, enabled=False):
        beyond = (log_tau.double() > math.log(torch.finfo(torch.float64).max)).any(-1)
        if bool(beyond.any()):
            return _log_domain_rows(q, k, v, key_valid, log_tau, delta,
                                    dropout, training, beyond)
        tau = log_tau.double().exp()
        if not bool(torch.isfinite(tau).all()):
            failed = (~torch.isfinite(tau)).any(-1)
            return _log_domain_rows(q, k, v, key_valid, log_tau, delta,
                                    dropout, training, failed)
        scores = torch.matmul(q.double(), k.double().transpose(-1, -2))
        keep = safe_valid[:, None, None, :]
        maximum = scores.masked_fill(~keep, -float("inf")).amax(-1, keepdim=True)
        centered = torch.where(keep, scores-maximum, torch.zeros_like(scores))
        scores = centered*tau[:, None, :, None]+delta.double()[:, None, None, :]
        if not bool(torch.isfinite(scores).all()):
            failed = (~torch.isfinite(scores)).flatten(1).any(-1)
            return _log_domain_rows(q, k, v, key_valid, log_tau, delta,
                                    dropout, training, failed)
        scores = scores/math.sqrt(q.shape[-1])
        scores = scores.masked_fill(~keep, -float("inf"))
        probabilities = torch.softmax(scores, dim=-1)
        probabilities = F.dropout(probabilities, p=dropout, training=training)
        # The logits/probabilities need the wide domain; the value aggregate
        # returns to the ordinary native precision used by the existing core.
        aggregate_dtype = torch.float64 if v.dtype == torch.float64 else torch.float32
        output = torch.matmul(probabilities.to(aggregate_dtype), v.to(aggregate_dtype))
    return output.to(v.dtype)


def de_stationary_attention(q, k, v, key_valid, tau, delta, dropout=0., training=False,
                           log_tau=None, overflow=None):
    """Official DSAttention equation, with an explicit full-precision core.

    ns_layers/SelfAttention_Family.py computes (Q K^T * tau + delta)/sqrt(d),
    softmax, attention dropout and A V. Keeping that sequence explicit avoids
    torch 2.1 CUDA fused-SDPA backward failures for finite, sharply rescaled
    logits. It introduces no clamp, new parameter, or change of valid samples.
    """
    if overflow is not None:
        if log_tau is None:
            raise ValueError("Overflow attention requires its original log-temperature")
        ordinary = ~overflow
        output = v.new_empty((*q.shape[:-1], v.shape[-1]))
        if bool(ordinary.any()):
            output[ordinary] = de_stationary_attention(
                q[ordinary], k[ordinary], v[ordinary], key_valid[ordinary],
                tau[ordinary], delta[ordinary], dropout, training,
                log_tau[ordinary])
        output[overflow] = _wide_temperature_attention(
            q[overflow], k[overflow], v[overflow], key_valid[overflow],
            log_tau[overflow], delta[overflow], dropout, training)
        return output
    # All-native-finite calls retain the original operator sequence and dropout
    # RNG consumption verbatim. Completed finite runs are therefore unchanged.
    safe_valid = key_valid.clone()
    safe_valid[:, -1] |= ~key_valid.any(-1)
    with torch.autocast(device_type=q.device.type, enabled=False):
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        query, key, value = q.to(dtype), k.to(dtype), v.to(dtype)
        scores = torch.matmul(query, key.transpose(-1, -2))
        scores = scores*tau.to(dtype)[:, None, :, None]+delta.to(dtype)[:, None, None, :]
        scores = scores/math.sqrt(query.shape[-1])
        scores = scores.masked_fill(~safe_valid[:, None, None, :], float("-inf"))
        # A native exp can be finite while tau*QK exceeds the native logit
        # range. Only *valid-key* failures require the wide branch: masked
        # infinities are already discarded by the original masked_fill.
        bad_logits = ((~torch.isfinite(scores)) & safe_valid[:, None, None, :]).flatten(1).any(-1)
        if bool(bad_logits.any()):
            original_log_tau = log_tau if log_tau is not None else tau.double().log()
            return de_stationary_attention(q, k, v, key_valid, tau, delta,
                dropout, training, original_log_tau, bad_logits)
        probabilities = torch.softmax(scores, dim=-1)
        probabilities = F.dropout(probabilities, p=dropout, training=training)
        output = torch.matmul(probabilities, value)
    return output.to(v.dtype)


class Projector(nn.Module):
    def __init__(self, window, output, hidden):
        super().__init__()
        self.series_conv = nn.Conv1d(window, 1, kernel_size=3, padding=1,
                                     padding_mode="circular", bias=False)
        self.network = nn.Sequential(nn.Linear(20, hidden), nn.ReLU(),
                                     nn.Linear(hidden, hidden), nn.ReLU(),
                                     nn.Linear(hidden, output, bias=False))

    def forward(self, raw, statistic):
        compressed = self.series_conv(raw)
        return self.network(torch.cat((compressed, statistic), 1).flatten(1))


class DeStationaryBlock(nn.Module):
    def __init__(self, hidden, heads, dropout):
        super().__init__()
        self.heads, self.width = heads, hidden//heads
        self.qkv = nn.Linear(hidden, 3*hidden)
        self.output = nn.Linear(hidden, hidden)
        self.norm1, self.norm2 = nn.LayerNorm(hidden), nn.LayerNorm(hidden)
        self.ff = nn.Sequential(nn.Linear(hidden, 2*hidden), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(2*hidden, hidden))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, valid, tau, delta, log_tau=None, overflow=None):
        b, n, hidden = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, self.width).permute(2, 0, 3, 1, 4)
        attended = de_stationary_attention(q, k, v, valid, tau, delta,
                                          self.dropout.p, self.training, log_tau, overflow)
        attended = attended.transpose(1, 2).reshape(b, n, hidden)
        x = self.norm1(x+self.dropout(self.output(attended)))
        x = self.norm2(x+self.dropout(self.ff(x)))
        return x*valid[..., None]


class Encoder(BaseEncoder):
    def __init__(self, window=200, hidden=32, dropout=.1, **kwargs):
        super().__init__(window, hidden, dropout, **kwargs)
        self.patch_size = min(10, self.window)
        if self.window % self.patch_size:
            raise ValueError("Nonstationary adapter window must divide into ten-record patches")
        self.tokens = self.window//self.patch_size
        # The common data loader supplies robust TRAIN coordinates. These fixed
        # buffers convert them to the official TRAIN StandardScaler coordinates.
        # Identity defaults keep standalone use and unfitted selfchecks valid.
        self.register_buffer("native_input_center", torch.zeros(10))
        self.register_buffer("native_input_scale", torch.ones(10))
        heads = next(h for h in (4, 2, 1) if self.hidden % h == 0)
        self.embedding = nn.Linear(10*self.patch_size, self.hidden)
        self.tau_projector = Projector(self.window, 1, self.hidden)
        self.delta_projector = Projector(self.window, self.tokens, self.hidden)
        self.blocks = nn.ModuleList([DeStationaryBlock(self.hidden, heads, self.dropout)
                                     for _ in range(2)])
        self.readout = nn.Linear(2*self.hidden, self.hidden)

    def forward(self, sequence, age, valid):
        raw, _, mask = compact(sequence, age, valid, self.window, self.window)
        # Centralizing the fixed transform here applies it equally to history,
        # current-inclusive observations, initial singletons and GLS fit calls.
        raw = torch.where(mask[..., None],
                          (raw-self.native_input_center)/self.native_input_scale,
                          torch.zeros_like(raw))
        x, mean, std = instance_normalize(raw, mask)
        log_tau = self.tau_projector(raw.detach(), std)
        tau, overflow = temperature_from_log(log_tau)
        delta = self.delta_projector(raw.detach(), mean)
        patches = x.reshape(len(x), self.tokens, self.patch_size*10)
        patch_valid = mask.reshape(len(x), self.tokens, self.patch_size).any(-1)
        x = self.embedding(patches)
        x = x+positional_encoding(self.tokens, self.hidden, x.device, x.dtype)
        x = x*patch_valid[..., None]
        for block in self.blocks:
            x = block(x, patch_valid, tau, delta, log_tau, overflow)
        feature = self.readout(torch.cat((x[:, -1], masked_mean(x, patch_valid)), -1))
        return zero_empty(feature, mask)
