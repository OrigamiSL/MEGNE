"""Sparse Mixture of Learned Kernels encoder adaptation, NMI 2024.

Per-sensor instance-standardized waveform, three receptive-field sizes,
depthwise learned convolution kernels, ReLU, masked feature-map means, and one
linear additive readout are retained. Ten-channel transfer and a continuous
feature head replace the paper's single-lead medical classification head.
Kernel widths are observation counts, not physical durations. No frequency or
raw-statistics branch is added; optional post-training pruning is not applied.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .common import BaseEncoder, compact, instance_normalize, masked_mean, zero_empty


class Encoder(BaseEncoder):
    def __init__(self, window=200, hidden=32, dropout=.1, **kwargs):
        super().__init__(window, hidden, dropout, **kwargs)
        self.kernel_sizes = (max(1, self.window//20), max(1, self.window//10), max(1, self.window//5))
        self.kernels_per_scale_per_sensor = 4
        self.filters = nn.ModuleList([nn.Conv1d(10, 40, k, groups=10) for k in self.kernel_sizes])
        self.readout = nn.Linear(120, self.hidden)

    def forward(self, sequence, age, valid):
        x, _, mask = compact(sequence, age, valid, self.window)
        x, _, _ = instance_normalize(x, mask)
        x = x.transpose(1, 2)
        features = []
        for k, conv in zip(self.kernel_sizes, self.filters):
            y = F.relu(conv(F.pad(x, ((k-1)//2, k-1-(k-1)//2))))
            features.append(masked_mean(y.transpose(1, 2), mask))
        feature = self.readout(torch.cat(features, -1))
        return zero_empty(feature, mask)
