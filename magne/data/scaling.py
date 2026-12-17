from dataclasses import asdict, dataclass

import numpy as np

from .access import SENSORS, TARGET


def observation_weights(frame):
    installation_count = frame.groupby("physical_engine_id").installation_id.transform("nunique").to_numpy()
    installation_size = frame.groupby("installation_id").installation_id.transform("size").to_numpy()
    return 1. / (installation_count * installation_size)


def weighted_quantiles(values, weights, probabilities):
    order = np.argsort(values)
    values, weights = np.asarray(values)[order], np.asarray(weights)[order]
    positions = (np.cumsum(weights) - .5 * weights) / weights.sum()
    return np.interp(probabilities, positions, values)


@dataclass
class Scaler:
    sensor_center: list
    sensor_scale: list
    target_center: float
    target_scale: float
    age_scale: float

    @classmethod
    def fit(cls, frame):
        weights = observation_weights(frame)
        quantiles = np.array([weighted_quantiles(frame[s].to_numpy(), weights, [.25, .5, .75]) for s in SENSORS])
        target = weighted_quantiles(frame[TARGET].to_numpy(), weights, [.25, .5, .75])
        return cls(quantiles[:, 1].tolist(), np.maximum(quantiles[:, 2] - quantiles[:, 0], 1e-4).tolist(), float(target[1]), max(float(target[2] - target[0]), 1.), max(float(frame.days_since_install.max()), 1.))

    def to_dict(self):
        return asdict(self)

    def sensors(self, frame):
        return ((frame[SENSORS].to_numpy(dtype=np.float32) - np.asarray(self.sensor_center, dtype=np.float32)) / np.asarray(self.sensor_scale, dtype=np.float32)).astype(np.float32)
