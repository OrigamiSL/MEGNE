"""Strict-past 68D histories: time, wash count and 66 antisymmetric areas."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from ..data.access import TARGET


@dataclass
class EngineSeries:
    engine: str
    frame: pd.DataFrame
    values: dict


def robust_sensors(rows, scaler):
    """Causal missing-value treatment beyond ten TRAIN-IQR units.

    No row is removed and no EGT target participates. Extreme controls are
    forward-filled from their last valid observation, or the training median.
    """
    raw = scaler.sensors(rows)
    valid = np.isfinite(raw) & (np.abs(raw) <= 10.)
    repaired = raw.copy()
    last = np.zeros(raw.shape[1], dtype=np.float32)
    for i in range(len(raw)):
        last = np.where(valid[i], raw[i], last)
        repaired[i] = last
    return repaired, valid


def signature_step(first, second, increment):
    return first + increment, second + np.outer(first, increment) + .5 * np.outer(increment, increment)


def build_series(frame, washes, scaler, device):
    """Every array except target is constructed without noninitial EGT labels."""
    result = {}
    for engine, rows in frame.groupby("physical_engine_id", sort=True):
        rows = rows.sort_values(["observation_datetime", "installation_id"]).reset_index(drop=True)
        x, sensor_valid = robust_sensors(rows, scaler)
        rows["repaired_sensor_count"] = (~sensor_valid).sum(-1)
        times = rows.observation_datetime.to_numpy(dtype="datetime64[ns]")
        days = ((times - times[0]) / np.timedelta64(1, "D")).astype(np.float64)
        event = washes[washes.physical_engine_id == engine].sort_values("wash_datetime")
        event_time = event.wash_datetime.to_numpy(dtype="datetime64[ns]")
        event_days = ((event_time - times[0]) / np.timedelta64(1, "D")).astype(np.float64)
        first, second = np.zeros(12), np.zeros((12, 12))
        history, interval_events = [], []
        previous_day, previous_x = 0., x[0].astype(float)
        count = int(np.sum(event_days <= 0))
        for i, day in enumerate(days):
            history.append(np.r_[first, ((second-second.T)/2)[np.triu_indices(12, 1)]].copy())
            prior_day = days[i - 1] if i else day
            in_gap = event_days[(event_days > prior_day) & (event_days <= day)] if i else []
            interval_events.append([(float(day - w), float(w), float(count + k + 1)) for k, w in enumerate(in_gap)])
            for w in in_gap:
                inc = np.zeros(12); inc[0] = (w - previous_day) / 100.
                first, second = signature_step(first, second, inc)
                inc = np.zeros(12); inc[-1] = .1
                first, second = signature_step(first, second, inc)
                previous_day = w
            inc = np.zeros(12); inc[0] = (day - previous_day) / 100.
            first, second = signature_step(first, second, inc)
            inc = np.zeros(12); inc[1:11] = x[i] - previous_x
            first, second = signature_step(first, second, inc)
            previous_day, previous_x = day, x[i].astype(float)
            count += len(in_gap)
        maximum_events = max(1, max(map(len, interval_events)))
        event_age = np.zeros((len(rows), maximum_events), np.float32)
        event_context = np.zeros((len(rows), maximum_events, 2), np.float32)
        event_mask = np.zeros_like(event_age)
        for i, ev in enumerate(interval_events):
            for j, (age, when, number) in enumerate(ev):
                event_age[i, j] = age
                event_context[i, j] = [np.log1p(max(when, 0.)), np.log1p(number)]
                event_mask[i, j] = 1.
        initial = (float(rows[TARGET].iloc[0]) - scaler.target_center) / scaler.target_scale
        installation = rows.installation_id.to_numpy()
        starts = np.zeros(len(rows), np.int64)
        start = 0
        for i in range(len(rows)):
            if i and installation[i] != installation[i - 1]:
                start = i
            starts[i] = start
        history = np.asarray(history, np.float32)
        history = np.sign(history) * np.log1p(np.abs(history)) / 5.
        history = history[:, [0, 11, *range(12, 78)]]
        values = dict(
            x=x, history=history, day=days.astype(np.float32),
            age=rows.days_since_install.to_numpy(np.float32) / scaler.age_scale,
            dt=np.r_[0., np.diff(days)].astype(np.float32), start=starts,
            event_age=event_age, event_context=event_context, event_mask=event_mask,
            reinstall=np.r_[0., installation[1:] != installation[:-1]].astype(np.float32),
            initial=np.full(len(rows), initial, np.float32),
            target=(rows[TARGET].to_numpy(np.float32)-scaler.target_center)/scaler.target_scale,
            known=rows.is_initial_reference.to_numpy(np.float32),
        )
        tensors = {key: torch.as_tensor(value, device=device) for key, value in values.items()}
        result[str(engine)] = EngineSeries(str(engine), rows, tensors)
    return result
