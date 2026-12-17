"""TimeMixer encoder adaptation (ICLR 2024), with native sensor-domain restore.

Three average-downsampled scales, temporal season/trend decomposition, bottom-up
season mixing, top-down trend mixing, and multi-scale sensor-domain readouts are
retained. The sum is de-normalized in the ten-sensor domain before a 10-to-hidden
feature map. No parallel mean/standard-deviation or distribution feature branch
is introduced. This is an endpoint-representation adaptation of FMM, not a new
future-sensor supervised task.
"""
import torch
from torch import nn

from .common import BaseEncoder, compact, instance_normalize, moving_average, average_downsample, zero_empty


class ScaleNorm(nn.Module):
    def __init__(self, eps=1e-5):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(1, 1, 10))
        self.bias = nn.Parameter(torch.zeros(1, 1, 10))

    def normalize(self, x, valid):
        z, mean, std = instance_normalize(x, valid, eps=self.eps)
        return (z*self.weight+self.bias)*valid[..., None], (mean, std)

    def restore(self, z, stats):
        mean, std = stats
        return (z-self.bias)/(self.weight+self.eps*self.eps)*std+mean


class PastDecomposableMixing(nn.Module):
    def __init__(self, lengths, hidden):
        super().__init__()
        self.cross = nn.Sequential(nn.Linear(hidden, 2*hidden), nn.GELU(),
                                   nn.Linear(2*hidden, hidden))
        self.season_down = nn.ModuleList([nn.Sequential(nn.Linear(a, b), nn.GELU(),
                                                         nn.Linear(b, b))
                                           for a, b in zip(lengths[:-1], lengths[1:])])
        self.trend_up = nn.ModuleList([nn.Sequential(nn.Linear(b, a), nn.GELU(),
                                                      nn.Linear(a, a))
                                        for a, b in zip(lengths[:-1], lengths[1:])])

    def forward(self, values, masks):
        season, trend = [], []
        for x, m in zip(values, masks):
            # This is the official PDM decomposition of *embedded* sequences,
            # distinct from pre_enc's raw normalized ten-sensor decomposition.
            tr = moving_average(x, m, kernel=5)
            season.append(self.cross(x-tr)*m[..., None])
            trend.append(self.cross(tr)*m[..., None])
        for i, module in enumerate(self.season_down):
            season[i+1] = (season[i+1]+module(season[i].transpose(1, 2)).transpose(1, 2))*masks[i+1][..., None]
        for i in reversed(range(len(self.trend_up))):
            trend[i] = (trend[i]+self.trend_up[i](trend[i+1].transpose(1, 2)).transpose(1, 2))*masks[i][..., None]
        return [(s+t)*m[..., None] for s, t, m in zip(season, trend, masks)]


class Encoder(BaseEncoder):
    def __init__(self, window=200, hidden=32, dropout=.1, **kwargs):
        super().__init__(window, hidden, dropout, **kwargs)
        if self.window < 4 or self.window % 4:
            raise ValueError("TimeMixer window must be divisible by four")
        # Common QC supplies repaired robust TRAIN coordinates. Fixed buffers
        # reproduce the native TRAIN StandardScaler before per-scale Normalize.
        self.register_buffer("native_input_center", torch.zeros(10))
        self.register_buffer("native_input_scale", torch.ones(10))
        self.lengths = [self.window, self.window//2, self.window//4]
        self.normalizers = nn.ModuleList([ScaleNorm() for _ in self.lengths])
        self.embedding = nn.Linear(10, self.hidden)
        self.pdm = PastDecomposableMixing(self.lengths, self.hidden)
        self.time_readouts = nn.ModuleList([nn.Linear(n, 1) for n in self.lengths])
        self.sensor_projection = nn.Linear(self.hidden, 10)
        self.trend_residual = nn.ModuleList([nn.Sequential(nn.Linear(n, n), nn.Linear(n, 1))
                                             for n in self.lengths])
        self.readout = nn.Linear(10, self.hidden)

    def forward(self, sequence, age, valid):
        x, _, mask = compact(sequence, age, valid, self.window, self.window)
        x = torch.where(mask[..., None],
                        (x-self.native_input_center)/self.native_input_scale,
                        torch.zeros_like(x))
        values, masks = [x], [mask]
        for _ in range(2):
            z, m = average_downsample(values[-1], masks[-1])
            values.append(z); masks.append(m)
        embeddings, residuals, stats = [], [], []
        for value, m, normalizer in zip(values, masks, self.normalizers):
            z, st = normalizer.normalize(value, m)
            # Official channel_independence=0 pre_enc: seasonal raw data enter
            # the embedding; raw trend is retained for the FMM residual below.
            # PDM subsequently splits latent embeddings, not this raw trend.
            trend = moving_average(z, m, kernel=5)
            embeddings.append(self.embedding(z-trend)*m[..., None])
            residuals.append(trend)
            stats.append(st)
        embeddings = self.pdm(embeddings, masks)
        outputs = []
        for h, tr, temporal, residual in zip(embeddings, residuals, self.time_readouts, self.trend_residual):
            latent = temporal(h.transpose(1, 2)).transpose(1, 2)
            outputs.append(self.sensor_projection(latent)+residual(tr.transpose(1, 2)).transpose(1, 2))
        sensor_readout = self.normalizers[0].restore(torch.stack(outputs).sum(0), stats[0])
        feature = self.readout(sensor_readout[:, 0])
        return zero_empty(feature, mask)
