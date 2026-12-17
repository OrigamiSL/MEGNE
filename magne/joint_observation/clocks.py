"""Training-only units for the two observed-time conditioning coordinates."""
import numpy as np

from ..data.scaling import observation_weights, weighted_quantiles


def fit_observation_clock_units(frame, engines):
    rows = frame[frame.physical_engine_id.isin(engines)].sort_values(
        ["physical_engine_id", "observation_datetime"])
    if rows.empty:
        raise ValueError("Clock units require training-engine observations")
    gap = rows.groupby("physical_engine_id").observation_datetime.diff().dt.total_seconds().div(86400.).fillna(0.)
    values = np.column_stack([
        np.log1p(rows.days_since_initial_observation.to_numpy()), np.log1p(gap.to_numpy())])
    weights = observation_weights(rows)
    units = [float(weighted_quantiles(values[:, j], weights, [.95])[0]) for j in range(2)]
    return [value if value > 0 else 1. for value in units]
