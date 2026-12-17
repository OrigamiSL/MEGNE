"""Current-only sensor validity, known initial margin, and wash metadata.

The historical W2/D1 data profiles select a relative sensor likelihood. This
adapter selects the absolute likelihood explicitly, without changing those
profiles or any other experiment's data route.
"""
from __future__ import annotations

import numpy as np
import torch

from scripts.experiments.J_sensor_differences.no_wash_absolute import build_series as absolute_series
from scripts.experiments.geometry_simple_controls.data import batch_chunk


def build_series(frame, washes, scaler, device):
    result = absolute_series(frame, washes, scaler, device)
    for engine, item in result.items():
        item.use_sensor_differences = False
        dates = item.frame.observation_datetime.to_numpy(dtype='datetime64[ns]')
        days = ((dates-dates[0])/np.timedelta64(1, 'D')).astype(np.float64)
        events = washes[washes.physical_engine_id.eq(engine)].sort_values('wash_datetime')
        event_days = ((events.wash_datetime.to_numpy(dtype='datetime64[ns]')-dates[0])/
                      np.timedelta64(1, 'D')).astype(np.float64)
        count = int(np.sum(event_days <= 0))
        intervals = []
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
