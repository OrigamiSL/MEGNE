"""Use unchanged engine histories, with all ten sensors and strict-past windows."""
import numpy as np
import torch

from .history import build_series as build_base, robust_sensors


def build_series(frame, washes, scaler, device):
    series = build_base(frame, washes, scaler, device)
    for item in series.values():
        _, valid = robust_sensors(item.frame, scaler)
        item.values["sensor_valid"] = torch.as_tensor(valid & valid[0], device=device)
    return series


def batch_chunk(series, engines, offset, chunk, window):
    selected = [series[e] for e in engines]
    device = selected[0].values["x"].device
    b = len(selected)
    maximum_events = max(s.values["event_age"].shape[1] for s in selected)
    out = {}
    keys = ["history", "day", "age", "dt", "initial", "target", "known", "reinstall", "x", "sensor_valid"]
    for key in keys:
        tail = selected[0].values[key].shape[1:]
        out[key] = torch.zeros((b, chunk, *tail), device=device)
    out["active"] = torch.zeros((b, chunk), dtype=torch.bool, device=device)
    out["event_age"] = torch.zeros((b, chunk, maximum_events), device=device)
    out["event_context"] = torch.zeros((b, chunk, maximum_events, 2), device=device)
    out["event_mask"] = torch.zeros((b, chunk, maximum_events), device=device)
    out["sequence"] = torch.zeros((b, chunk, 10, window), device=device)
    out["sequence_age"] = torch.zeros((b, chunk, window), device=device)
    out["valid"] = torch.zeros((b, chunk, window), dtype=torch.bool, device=device)
    out["initial_x"] = torch.stack([s.values["x"][0] for s in selected])
    out["previous_x"] = torch.stack([s.values["x"][max(0, min(offset-1, len(s.frame)-1))] for s in selected])
    out["initial_event"] = torch.tensor([[float(s.frame.has_wash.iloc[0]),
                                         np.log1p(float(s.frame.days_since_wash.iloc[0]))] for s in selected],
                                       dtype=torch.float32, device=device)
    out["length"] = torch.tensor([len(s.frame)-1 for s in selected], device=device).clamp_min(1)
    position = torch.arange(window, device=device)
    for k, s in enumerate(selected):
        size = min(chunk, len(s.frame)-offset)
        if size <= 0:
            continue
        index = torch.arange(offset, offset+size, device=device)
        for key in keys:
            out[key][k, :size] = s.values[key][index]
        out["active"][k, :size] = True
        j = s.values["event_age"].shape[1]
        for key in ["event_age", "event_mask"]:
            out[key][k, :size, :j] = s.values[key][index]
        out["event_context"][k, :size, :j] = s.values["event_context"][index]
        # Endpoint i is excluded. Current measurements appear only in x.
        indices = index[:, None] - window + position[None]
        valid = (indices >= s.values["start"][index, None]) & (indices < index[:, None])
        safe = indices.clamp_min(0)
        out["sequence"][k, :size] = (s.values["x"][safe]*valid[:, :, None]).transpose(1, 2)
        out["sequence_age"][k, :size] = s.values["age"][safe]*valid
        out["valid"][k, :size] = valid
    return out


def fit_observation(frame, engines, scaler):
    """Weighted forward regression dx = h * dmargin + noise, TRAIN engines only.

    Half the difference-residual covariance initializes each of the two iid
    sensor errors (current/reference). This is an initialization assumption,
    not a claim that the fitted residuals are pure physical measurement noise.
    """
    rows = frame[frame.physical_engine_id.isin(engines)]
    dxs, dys, weights = [], [], []
    for _, group in rows.groupby("physical_engine_id", sort=True):
        group = group.sort_values("observation_datetime")
        x = robust_sensors(group, scaler)[0].astype(np.float64)
        y = group.target_egthdm_c.to_numpy(float)/scaler.target_scale
        dxs.append(x[1:]-x[0]); dys.append(y[1:]-y[0])
        weights.append(np.full(len(group)-1, 1./max(len(group)-1, 1)))
    x, y, weight = np.concatenate(dxs), np.concatenate(dys), np.concatenate(weights)
    weight /= weight.sum()
    h = (weight*y) @ x / max(float(weight @ (y*y)), 1e-8)
    residual = x-y[:, None]*h[None]
    covariance = .5*(residual.T @ (weight[:, None]*residual))
    covariance += np.eye(10)*1e-3
    return {"sensitivity": h.tolist(), "covariance": covariance.tolist()}
