"""Closed-form Continuous-time (CfC) encoder adaptation, NMI 2022.

Full learned time interpolation between two nonlinear state/input branches.
Actual positive elapsed days drive the gate. No ODE solver, fixed observation
spacing, exponential wash kernel, sensor summary, or GDNN branch is added.
"""
import torch
from torch import nn

from .common import BaseEncoder, compact, zero_empty


class CfcCell(nn.Module):
    def __init__(self, hidden, dropout):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(10+hidden, 2*hidden), nn.SiLU(),
                                      nn.Dropout(dropout), nn.Linear(2*hidden, 2*hidden), nn.SiLU())
        self.ff1, self.ff2 = nn.Linear(2*hidden, hidden), nn.Linear(2*hidden, hidden)
        self.time_a, self.time_b = nn.Linear(2*hidden, hidden), nn.Linear(2*hidden, hidden)

    def forward(self, x, state, elapsed):
        h = self.backbone(torch.cat((x, state), -1))
        gate = torch.sigmoid(self.time_a(h)*elapsed[:, None]+self.time_b(h))
        return torch.tanh(self.ff1(h))*(1-gate)+gate*torch.tanh(self.ff2(h))


class Encoder(BaseEncoder):
    def __init__(self, window=200, hidden=32, dropout=.1, **kwargs):
        super().__init__(window, hidden, dropout, **kwargs)
        self.cell = CfcCell(self.hidden, self.dropout)
        self.readout = nn.Linear(self.hidden, self.hidden)

    def forward(self, sequence, age, valid):
        x, times, mask = compact(sequence, age, valid, self.window)
        observed_pairs = mask[:, 1:] & mask[:, :-1]
        if bool((((times[:, 1:]-times[:, :-1]) < 0) & observed_pairs).any()):
            raise ValueError("CfC requires chronological physical timestamps, not a resetting installation-age clock")
        state = x.new_zeros(len(x), self.hidden)
        previous = times.new_zeros(len(x))
        has_previous = torch.zeros(len(x), device=x.device, dtype=torch.bool)
        for i in range(x.shape[1]):
            active = mask[:, i]
            elapsed = torch.where(has_previous, (times[:, i]-previous).clamp_min(0),
                                  torch.zeros_like(previous))
            updated = self.cell(x[:, i], state, elapsed)
            state = torch.where(active[:, None], updated, state)
            previous = torch.where(active, times[:, i], previous)
            has_previous = has_previous | active
        return zero_empty(self.readout(state), mask)
