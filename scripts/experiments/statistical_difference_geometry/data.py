"""Causal distribution coordinates; raw measurements stop at this boundary."""
from __future__ import annotations

import numpy as np
import torch

from magne.ablations.structural.features import CommonQuantileCoordinates
from scripts.experiments.shared_observation_geometry import data as source
from scripts.experiments.final_validation_benchmark.models import moment_only, wasserstein2

PATCH_SIZE = 10
VARIANTS = ('wasserstein2', 'only_d1')


def causal_coordinates(x, installation, *, quantiles=False):
    """Trailing, current-inclusive windows reset at each installation.

    The first physical-engine reference is the singleton first observation,
    never a window reaching into future observations.
    """
    x = np.asarray(x, dtype=np.float32)
    count = len(x)
    values = np.zeros((count, 10, 1, PATCH_SIZE), np.float32)
    valid = np.zeros((count, 1, 1, PATCH_SIZE), bool)
    moments = np.empty((count, 20), np.float32)
    start = 0
    for i in range(count):
        if i and installation[i] != installation[i-1]:
            start = i
        past = x[max(start, i-PATCH_SIZE+1):i+1]
        width = len(past)
        values[i, :, 0, -width:] = past.T
        valid[i, 0, 0, -width:] = True
        precise = past.astype(np.float64)
        mean = precise.mean(0)
        std = np.sqrt(((precise-mean)**2).mean(0)+moment_only.EPSILON)
        moments[i] = np.stack([mean, std], -1).reshape(-1)
    if not quantiles:
        return moments, None
    with torch.no_grad():
        q = CommonQuantileCoordinates(PATCH_SIZE)(torch.from_numpy(values), torch.from_numpy(valid))
    return moments, q[:, :, 0].flatten(1).numpy()


def build_series(frame, washes, scaler, device, variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    result = source.build_series(frame, washes, scaler, device)
    for item in result.values():
        z, q = causal_coordinates(item.values['x'].cpu().numpy(),
                                  item.frame.installation_id.to_numpy(),
                                  quantiles=variant == 'wasserstein2')
        item.values['statistic_x'] = torch.as_tensor(z, device=device)
        if q is not None:
            item.values['quantile_x'] = torch.as_tensor(q, device=device)
        item.statistical_variant = variant
    return result


def batch_chunk(series, engines, offset, chunk, window):
    raw = source.batch_chunk(series, engines, offset, chunk, window)
    variant = series[engines[0]].statistical_variant
    if any(series[e].statistical_variant != variant for e in engines):
        raise ValueError('Cannot mix moment and distribution batches')
    current = raw['x'].new_zeros((*raw['active'].shape, 20))
    previous, initial, initial_valid = [], [], []
    qcurrent = qprevious = qinitial = None
    if variant == 'wasserstein2':
        width = series[engines[0]].values['quantile_x'].shape[-1]
        qcurrent = current.new_zeros((*raw['active'].shape, width))
        qprevious, qinitial = [], []
    for row, engine in enumerate(engines):
        item = series[engine]
        size = min(chunk, len(item.frame)-offset)
        prior_index = max(0, min(offset-1, len(item.frame)-1))
        if size > 0:
            current[row, :size] = item.values['statistic_x'][offset:offset+size]
        previous.append(item.values['statistic_x'][prior_index])
        initial.append(item.values['statistic_x'][0])
        initial_valid.append(item.values['sensor_valid'][0])
        if qcurrent is not None:
            if size > 0:
                qcurrent[row, :size] = item.values['quantile_x'][offset:offset+size]
            qprevious.append(item.values['quantile_x'][prior_index])
            qinitial.append(item.values['quantile_x'][0])
    transform = wasserstein2.prepare_batch if variant == 'wasserstein2' else moment_only.prepare_batch
    out = transform(raw, current, torch.stack(previous))
    # initial_x now contains only twenty moment coordinates, never raw10.
    out['initial_x'] = torch.stack(initial)
    out['sensor_valid'] = out['sensor_valid'] * torch.stack(initial_valid)[:, None].repeat_interleave(2, -1)
    previous_all = torch.cat([out['previous_x'][:, None], current[:, :-1]], 1)
    differences = [current-out['initial_x'][:, None], current-previous_all]
    if qcurrent is not None:
        qprev_all = torch.cat([torch.stack(qprevious)[:, None], qcurrent[:, :-1]], 1)
        differences += [qcurrent-torch.stack(qinitial)[:, None], qcurrent-qprev_all]
    out['statistical_differences'] = torch.cat(differences, -1)*out['active'][..., None]
    out['statistical_variant'] = variant
    assert_model_batch(out, variant)
    return out


def assert_model_batch(batch, variant):
    prohibited = {'sequence', 'raw_x', 'history', 'current_minus_initial', 'current_minus_previous'}
    if prohibited.intersection(batch):
        raise AssertionError('Ordered raw sensor information crossed the boundary')
    qwidth = CommonQuantileCoordinates(PATCH_SIZE).feature_dim
    width = 40 if variant == 'only_d1' else 40+20*qwidth
    if (batch['x'].shape[-1] != 20 or batch['initial_x'].shape[-1] != 20
            or batch['previous_x'].shape[-1] != 20
            or batch['statistical_differences'].shape[-1] != width):
        raise AssertionError('Unexpected statistical observation or compensation width')
    expected = 2 if variant == 'only_d1' else 2+qwidth
    if batch['sequence_statistics'].shape[-1] != expected:
        raise AssertionError('Unexpected historical sensor representation')
    return True
