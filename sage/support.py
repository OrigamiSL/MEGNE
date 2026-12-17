"""Data, model and metric utilities for the retained SAGE EGT-margin experiment."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd


from .backbone import AbsoluteRUL


DEFAULT_SENSORS = [
    "ZT49", "ZPCN12", "ZPCN25", "ZVSV", "ZVBV",
    "ZVB1F", "ZVB1R", "ZVB2F", "ZPHSF", "ZPHSR",
]
SENSORS = list(DEFAULT_SENSORS)
WASH_CONTEXT = [
    "days_since_interval_start",
    "prior_wash_count",
    "interval_starts_after_wash",
]
TARGET = "target_egthdm_c"
THRESHOLD = 40.0
KEYS = ["segment_id", "physical_engine_id", "observation_index"]


def seed_everything(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def weighted_quantile(values, quantiles, weights):
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values, weights = values[valid], weights[valid]
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    positions = (np.cumsum(weights) - 0.5 * weights) / weights.sum()
    return np.interp(np.asarray(quantiles), positions, values)


def row_weights(frame):
    segment_count = frame.groupby("physical_engine_id")["segment_id"].transform("nunique")
    segment_length = frame.groupby(
        ["physical_engine_id", "segment_id"]
    )["segment_id"].transform("size")
    return 1.0 / (
        segment_count.to_numpy(dtype=np.float64)
        * segment_length.to_numpy(dtype=np.float64)
    )


class RobustScaler:
    def __init__(self, medians, iqrs, target_scale):
        self.medians = medians
        self.iqrs = iqrs
        self.target_scale = target_scale

    @classmethod
    def fit(cls, frame, target_column):
        weights = row_weights(frame)
        medians, iqrs = {}, {}
        for sensor in SENSORS:
            q1, median, q3 = weighted_quantile(
                frame[sensor].to_numpy(dtype=np.float64),
                [0.25, 0.5, 0.75],
                weights,
            )
            medians[sensor] = float(median)
            iqrs[sensor] = max(float(q3 - q1), 1e-6)
        target_scale = float(
            weighted_quantile(
                frame[target_column].to_numpy(dtype=np.float64), [0.5], weights
            )[0]
        )
        if target_scale <= 0:
            target_scale = float(
                frame.loc[frame[target_column] > 0, target_column].median()
            )
        return cls(medians, iqrs, target_scale)

    def transform(self, frame):
        result = np.empty((len(frame), len(SENSORS)), dtype=np.float32)
        for index, sensor in enumerate(SENSORS):
            values = frame[sensor].fillna(self.medians[sensor]).to_numpy(dtype=np.float64)
            result[:, index] = (
                (values - self.medians[sensor]) / self.iqrs[sensor]
            ).astype(np.float32)
        return result

    def to_dict(self):
        return {
            "sensors": SENSORS,
            "medians": self.medians,
            "iqrs": self.iqrs,
            "target_scale_days": self.target_scale,
        }


class ClockScaler:
    def __init__(
        self,
        global_days,
        renewal_days,
        wash_count,
        use_wash_context=True,
        use_reference_clock=False,
        reference_days=None,
    ):
        self.global_days = max(float(global_days), 1.0)
        self.renewal_days = max(float(renewal_days), 1.0)
        self.wash_count = max(float(wash_count), 1.0)
        self.use_wash_context = bool(use_wash_context)
        self.use_reference_clock = bool(use_reference_clock)
        self.reference_days = max(
            float(reference_days if reference_days is not None else renewal_days),
            1.0,
        )

    @classmethod
    def fit(cls, frame, use_wash_context=True, use_reference_clock=False):
        reference_days = (
            frame["days_since_postwash_reference"].max()
            if use_reference_clock else None
        )
        return cls(
            frame["days_since_install"].max(),
            frame["days_since_interval_start"].max(),
            frame["prior_wash_count"].max(),
            use_wash_context,
            use_reference_clock,
            reference_days,
        )

    def global_age(self, frame):
        return frame["days_since_install"].to_numpy(dtype=np.float32) / self.global_days

    def wash_context(self, frame):
        if not self.use_wash_context:
            return np.empty((len(frame), 0), dtype=np.float32)
        values = [
            frame["days_since_interval_start"].to_numpy(dtype=np.float32)
            / self.renewal_days,
            frame["prior_wash_count"].to_numpy(dtype=np.float32)
            / self.wash_count,
            frame["interval_starts_after_wash"].to_numpy(dtype=np.float32),
        ]
        if self.use_reference_clock:
            values.append(
                frame["days_since_postwash_reference"].to_numpy(dtype=np.float32)
                / self.reference_days
            )
        return np.stack(values, axis=-1)

    def to_dict(self):
        return {
            "global_age_reference_days": self.global_days,
            "renewal_age_reference_days": self.renewal_days,
            "wash_count_reference": self.wash_count,
            "wash_context": (
                WASH_CONTEXT
                + (["days_since_postwash_reference"] if self.use_reference_clock else [])
                if self.use_wash_context else []
            ),
            "postwash_reference_clock_days": (
                self.reference_days if self.use_reference_clock else None
            ),
        }


def build_windows(
    frame,
    engines,
    sensor_scaler,
    clock_scaler,
    target_column,
    window,
    min_history=1,
    endpoint_eligible_column=None,
):
    selected = frame[frame["physical_engine_id"].isin(set(map(str, engines)))].copy()
    sensors = sensor_scaler.transform(selected)
    global_age = clock_scaler.global_age(selected)
    wash_context = clock_scaler.wash_context(selected)
    selected["_position"] = np.arange(len(selected))
    sequences, labels, ages, contexts, masks, metadata = [], [], [], [], [], []
    for segment_id, segment in selected.groupby("segment_id", sort=True):
        segment = segment.sort_values("observation_index")
        if len(segment) < min_history:
            continue
        positions = segment["_position"].to_numpy(dtype=np.int64)
        segment_sensors = sensors[positions]
        segment_age = global_age[positions]
        segment_context = wash_context[positions]
        for endpoint in range(min_history - 1, len(segment)):
            row = segment.iloc[endpoint]
            if endpoint_eligible_column is not None and not bool(
                row[endpoint_eligible_column]
            ):
                continue
            start = max(0, endpoint - window + 1)
            length = endpoint - start + 1
            valid_slice = slice(window - length, window)
            sequence = np.zeros((len(SENSORS), window), dtype=np.float32)
            age = np.zeros(window, dtype=np.float32)
            context = np.zeros((window, segment_context.shape[-1]), dtype=np.float32)
            valid = np.zeros(window, dtype=bool)
            sequence[:, valid_slice] = segment_sensors[start : endpoint + 1].T
            age[valid_slice] = segment_age[start : endpoint + 1]
            context[valid_slice] = segment_context[start : endpoint + 1]
            valid[valid_slice] = True
            sequences.append(sequence)
            labels.append(float(row[target_column]) / sensor_scaler.target_scale)
            ages.append(age)
            contexts.append(context)
            masks.append(valid)
            metadata.append(
                {
                    "segment_id": segment_id,
                    "physical_engine_id": str(row["physical_engine_id"]),
                    "observation_datetime": row["observation_datetime"],
                    "observation_index": int(row["observation_index"]),
                    "effective_history": length,
                    "target_egthdm_c": float(row[target_column]),
                    "days_since_install": float(row["days_since_install"]),
                    "days_since_interval_start": float(row["days_since_interval_start"]),
                    **(
                        {
                            "days_since_postwash_reference": float(
                                row["days_since_postwash_reference"]
                            )
                        }
                        if "days_since_postwash_reference" in row.index else {}
                    ),
                    "prior_wash_count": int(row["prior_wash_count"]),
                    "interval_starts_after_wash": int(row["interval_starts_after_wash"]),
                    "segment_progress": endpoint / max(len(segment) - 1, 1),
                }
            )
    return (
        np.asarray(sequences),
        np.asarray(labels),
        np.asarray(ages),
        np.asarray(contexts),
        np.asarray(masks),
        pd.DataFrame(metadata),
    )


def sampling_weights(metadata):
    table = metadata.copy()
    table["stage"] = np.minimum((table["segment_progress"] * 10).astype(int), 9)
    segment_count = table.groupby("physical_engine_id")["segment_id"].transform("nunique")
    stage_count = table.groupby(
        ["physical_engine_id", "segment_id"]
    )["stage"].transform("nunique")
    bin_count = table.groupby(
        ["physical_engine_id", "segment_id", "stage"]
    )["stage"].transform("size")
    weights = 1.0 / (
        segment_count.to_numpy(dtype=np.float64)
        * stage_count.to_numpy(dtype=np.float64)
        * bin_count.to_numpy(dtype=np.float64)
    )
    return weights / weights.mean()


def inner_split(engines, seed):
    engines = np.asarray(sorted(map(str, engines)), dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(engines)
    valid_count = max(1, int(round(len(engines) * 0.2)))
    return engines[valid_count:], engines[:valid_count]


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def load_full_frame(path):
    frame = pd.read_csv(path, parse_dates=["observation_datetime"])
    required = set(SENSORS) | {
        "segment_id",
        "physical_engine_id",
        "observation_index",
        "days_since_install",
        "days_since_interval_start",
        "prior_wash_count",
        "interval_starts_after_wash",
        TARGET,
        "event_observed_40c",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    frame = frame.dropna(subset=[TARGET]).copy()
    frame["physical_engine_id"] = frame["physical_engine_id"].astype(str)
    return frame.sort_values(
        ["physical_engine_id", "segment_id", "observation_index"]
    ).reset_index(drop=True)


def margin_metrics(prediction, target, metadata):
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    error = prediction - target
    table = metadata[["physical_engine_id", "segment_id"]].copy()
    table["se"] = error**2
    table["ae"] = np.abs(error)
    engine = table.groupby("physical_engine_id").agg(mse=("se", "mean"), mae=("ae", "mean"))
    segment = table.groupby("segment_id").agg(mse=("se", "mean"), mae=("ae", "mean"))
    return {
        "egt_point_rmse_c": float(np.sqrt(np.mean(error**2))),
        "egt_point_mae_c": float(np.mean(np.abs(error))),
        "egt_engine_macro_rmse_c": float(np.sqrt(engine.mse).mean()),
        "egt_engine_macro_mae_c": float(engine.mae.mean()),
        "egt_segment_macro_rmse_c": float(np.sqrt(segment.mse).mean()),
        "egt_segment_macro_mae_c": float(segment.mae.mean()),
        "samples": int(len(table)),
        "engines": int(len(engine)),
        "segments": int(len(segment)),
    }


def threshold_detection_metrics(predictions, thresholds=(40.0, 30.0, 20.0)):
    """Evaluate trajectory-level threshold detection without inventing event times.

    Detection is sensitivity among segments whose measured EGT margin reaches
    the threshold.  False-alarm rate is evaluated among the complementary
    segments.  A segment is positive when any observed endpoint is at or below
    the threshold.  No timestamp is imputed when a model misses an event.
    """
    rows = []
    for segment_id, group in predictions.groupby("segment_id", sort=False):
        target = group[TARGET].to_numpy(dtype=np.float64)
        prediction = group["prediction_egthdm_c"].to_numpy(dtype=np.float64)
        row = {"segment_id": segment_id}
        for threshold in thresholds:
            suffix = f"{int(threshold)}c"
            row[f"true_{suffix}"] = bool(np.any(target <= threshold))
            row[f"predicted_{suffix}"] = bool(np.any(prediction <= threshold))
        rows.append(row)
    events = pd.DataFrame(rows)
    metrics = {}
    counts = {}
    for threshold in thresholds:
        suffix = f"{int(threshold)}c"
        true_event = events[f"true_{suffix}"].to_numpy(dtype=bool)
        predicted_event = events[f"predicted_{suffix}"].to_numpy(dtype=bool)
        reached = int(true_event.sum())
        not_reached = int((~true_event).sum())
        detected = int((true_event & predicted_event).sum())
        false_alarms = int((~true_event & predicted_event).sum())
        metrics[f"detection_rate_{suffix}"] = (
            float(detected / reached) if reached else float("nan")
        )
        metrics[f"false_alarm_rate_{suffix}"] = (
            float(false_alarms / not_reached) if not_reached else float("nan")
        )
        counts[suffix] = {
            "true_reached_segments": reached,
            "detected_segments": detected,
            "true_not_reached_segments": not_reached,
            "false_alarm_segments": false_alarms,
        }
    return metrics, counts, events


def eight_metric_summary(predictions):
    """Return the agreed two margin errors and six threshold event rates."""
    error = (
        predictions["prediction_egthdm_c"].to_numpy(dtype=np.float64)
        - predictions[TARGET].to_numpy(dtype=np.float64)
    )
    threshold_metrics, counts, events = threshold_detection_metrics(predictions)
    metrics = {
        "egt_rmse_c": float(np.sqrt(np.mean(error ** 2))),
        "egt_mae_c": float(np.mean(np.abs(error))),
        **threshold_metrics,
    }
    return metrics, counts, events


def enrich_predictions(metadata, prediction, target, frame):
    result = metadata.copy().rename(columns={"target_egthdm_c": TARGET})
    result[TARGET] = target
    result["prediction_egthdm_c"] = prediction
    result["egt_error_c"] = prediction - target
    extra = frame[KEYS + ["event_observed_40c", "observation_datetime"]].copy()
    extra["physical_engine_id"] = extra["physical_engine_id"].astype(str)
    result["physical_engine_id"] = result["physical_engine_id"].astype(str)
    return result.drop(columns=["observation_datetime"]).merge(
        extra, on=KEYS, how="left", validate="one_to_one"
    )
