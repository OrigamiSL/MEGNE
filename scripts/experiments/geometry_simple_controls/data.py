"""Existing sensor interfaces and metadata events, without a summary branch."""
from __future__ import annotations
import numpy as np
import torch
from magne.joint_observation.data import build_series as relative_series
from scripts.experiments.J_sensor_differences.no_wash_absolute import build_series as absolute_series

DIFFERENCE_PROFILES = ('wasserstein2', 'only_d1')


def build_series(frame, washes, scaler, device, variant):
    difference = variant in DIFFERENCE_PROFILES
    result = (relative_series if difference else absolute_series)(frame, washes, scaler, device)
    for engine, item in result.items():
        item.use_sensor_differences = difference
        item.values.pop('history', None)
        if difference:
            continue
        # Keep exactly the existing event metadata convention. No sensor or EGT
        # difference is computed to create these time/count fields.
        dates = item.frame.observation_datetime.to_numpy(dtype='datetime64[ns]')
        days = ((dates-dates[0])/np.timedelta64(1, 'D')).astype(np.float64)
        events = washes[washes.physical_engine_id.eq(engine)].sort_values('wash_datetime')
        event_days = ((events.wash_datetime.to_numpy(dtype='datetime64[ns]')-dates[0])/
                      np.timedelta64(1, 'D')).astype(np.float64)
        count = int(np.sum(event_days <= 0)); intervals = []
        for i, day in enumerate(days):
            prior = days[i-1] if i else day
            occurred = event_days[(event_days > prior) & (event_days <= day)] if i else []
            intervals.append([(float(day-w), float(w), count+k+1) for k, w in enumerate(occurred)])
            count += len(occurred)
        width = max(1, max(map(len, intervals)))
        age = np.zeros((len(days), width), np.float32)
        context = np.zeros((len(days), width, 2), np.float32)
        mask = np.zeros_like(age)
        for i, interval in enumerate(intervals):
            for j, (elapsed, when, number) in enumerate(interval):
                age[i, j] = elapsed
                context[i, j] = [np.log1p(max(when, 0.)), np.log1p(number)]
                mask[i, j] = 1.
        for key, value in [('event_age', age), ('event_context', context), ('event_mask', mask)]:
            item.values[key] = torch.as_tensor(value, device=device)
    return result


def batch_chunk(series, engines, offset, chunk, window):
    selected = [series[e] for e in engines]
    difference = selected[0].use_sensor_differences
    if any(s.use_sensor_differences != difference for s in selected):
        raise ValueError('Cannot mix sensor interfaces in one batch')
    device = selected[0].values['x'].device; b = len(selected)
    keys = ['day', 'age', 'dt', 'initial', 'target', 'known', 'reinstall', 'x', 'sensor_valid']
    out = {k: torch.zeros((b, chunk, *selected[0].values[k].shape[1:]), device=device)
           for k in keys}
    width = max(s.values['event_age'].shape[1] for s in selected)
    out.update(active=torch.zeros((b, chunk), dtype=torch.bool, device=device),
        event_age=torch.zeros((b, chunk, width), device=device),
        event_context=torch.zeros((b, chunk, width, 2), device=device),
        event_mask=torch.zeros((b, chunk, width), device=device),
        sequence=torch.zeros((b, chunk, 10, window), device=device),
        sequence_age=torch.zeros((b, chunk, window), device=device),
        valid=torch.zeros((b, chunk, window), dtype=torch.bool, device=device))
    if difference:
        out['initial_x'] = torch.stack([s.values['x'][0] for s in selected])
    out['previous_x'] = torch.stack([s.values['x'][max(0, min(offset-1, len(s.frame)-1))] for s in selected])
    out['initial_event'] = torch.tensor([[float(s.frame.has_wash.iloc[0]),
        np.log1p(float(s.frame.days_since_wash.iloc[0]))] for s in selected],
        dtype=torch.float32, device=device)
    out['length'] = torch.tensor([max(len(s.frame)-1, 1) for s in selected], device=device)
    position = torch.arange(window, device=device)
    for k, item in enumerate(selected):
        size = min(chunk, len(item.frame)-offset)
        if size <= 0:
            continue
        index = torch.arange(offset, offset+size, device=device)
        for key in keys:
            out[key][k, :size] = item.values[key][index]
        out['active'][k, :size] = True
        n = item.values['event_age'].shape[1]
        for key in ['event_age', 'event_mask']:
            out[key][k, :size, :n] = item.values[key][index]
        out['event_context'][k, :size, :n] = item.values['event_context'][index]
        indices = index[:, None]-window+position[None]
        valid = (indices >= item.values['start'][index, None]) & (indices < index[:, None])
        safe = indices.clamp_min(0)
        out['sequence'][k, :size] = (item.values['x'][safe]*valid[:, :, None]).transpose(1, 2)
        out['sequence_age'][k, :size] = item.values['age'][safe]*valid
        out['valid'][k, :size] = valid
    return out
