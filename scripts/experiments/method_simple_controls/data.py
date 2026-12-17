"""No-difference streams; native encoders receive elapsed physical days."""
from __future__ import annotations
import numpy as np
import torch
from magne.joint_observation.history import EngineSeries
from scripts.experiments.geometry_simple_controls.data import (
    build_series as sensor_series, batch_chunk as sensor_batch,
)


def _metadata_series(frame, washes, scaler, device):
    result = {}
    for engine, group in frame.groupby('physical_engine_id', sort=True):
        rows = group.sort_values(['observation_datetime', 'installation_id']).reset_index(drop=True).copy()
        dates = rows.observation_datetime.to_numpy(dtype='datetime64[ns]')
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
        ages = np.zeros((len(rows), width), np.float32)
        contexts = np.zeros((len(rows), width, 2), np.float32)
        masks = np.zeros_like(ages)
        for i, values in enumerate(intervals):
            for j, (elapsed, when, number) in enumerate(values):
                ages[i, j] = elapsed; contexts[i, j] = [np.log1p(max(when, 0.)), np.log1p(number)]
                masks[i, j] = 1.
        installs = rows.installation_id.to_numpy(); starts = np.zeros(len(rows), np.int64); start = 0
        for i in range(len(rows)):
            if i and installs[i] != installs[i-1]:
                start = i
            starts[i] = start
        initial = (float(rows.initial_egthdm_c.iloc[0])-scaler.target_center)/scaler.target_scale
        values = dict(initial=np.full(len(rows), initial, np.float32),
            target=(rows.target_egthdm_c.to_numpy(np.float32)-scaler.target_center)/scaler.target_scale,
            known=rows.is_initial_reference.to_numpy(np.float32), start=starts,
            dt=np.r_[0., np.diff(days)].astype(np.float32),
            event_age=ages, event_context=contexts, event_mask=masks)
        result[str(engine)] = EngineSeries(str(engine), rows,
            {k: torch.as_tensor(v, device=device) for k, v in values.items()})
        result[str(engine)].method_variant = 'no_gdnn'
    return result


def build_series(frame, washes, scaler, device, variant):
    if variant == 'no_gdnn':
        return _metadata_series(frame, washes, scaler, device)
    result = sensor_series(frame, washes, scaler, device, variant)
    for item in result.values():
        item.method_variant = variant
        dates = item.frame.observation_datetime.to_numpy(dtype='datetime64[ns]')
        days = ((dates-dates[0])/np.timedelta64(1, 'D')).astype(np.float32)
        item.values['elapsed_days'] = torch.as_tensor(days, device=device)
    return result


def batch_chunk(series, engines, offset, chunk, window):
    selected = [series[e] for e in engines]
    if selected[0].method_variant != 'no_gdnn':
        out = sensor_batch(series, engines, offset, chunk, window)
        position = torch.arange(window, device=out['sequence'].device)
        for k, item in enumerate(selected):
            size = min(chunk, len(item.frame)-offset)
            if size <= 0:
                continue
            index = torch.arange(offset, offset+size, device=position.device)
            indices = index[:, None]-window+position[None]
            out['sequence_age'][k, :size] = item.values['elapsed_days'][indices.clamp_min(0)]*out['valid'][k, :size]
        if 'initial_x' in out or 'history' in out:
            raise AssertionError('A deleted difference/summary input survived')
        return out
    device = selected[0].values['initial'].device; b = len(selected)
    width = max(s.values['event_age'].shape[1] for s in selected)
    out = {k: torch.zeros((b, chunk), device=device) for k in ('initial', 'target', 'known', 'dt')}
    out.update(active=torch.zeros((b, chunk), dtype=torch.bool, device=device),
        event_age=torch.zeros((b, chunk, width), device=device),
        event_context=torch.zeros((b, chunk, width, 2), device=device),
        event_mask=torch.zeros((b, chunk, width), device=device),
        initial_event=torch.tensor([[float(s.frame.has_wash.iloc[0]),
            np.log1p(float(s.frame.days_since_wash.iloc[0]))] for s in selected], dtype=torch.float32, device=device),
        length=torch.tensor([max(len(s.frame)-1, 1) for s in selected], device=device))
    for k, item in enumerate(selected):
        size = min(chunk, len(item.frame)-offset)
        if size <= 0:
            continue
        index = torch.arange(offset, offset+size, device=device)
        for key in ('initial', 'target', 'known', 'dt'):
            out[key][k, :size] = item.values[key][index]
        width_i = item.values['event_age'].shape[1]
        for key in ('event_age', 'event_mask'):
            out[key][k, :size, :width_i] = item.values[key][index]
        out['event_context'][k, :size, :width_i] = item.values['event_context'][index]
        out['active'][k, :size] = True
    return out
