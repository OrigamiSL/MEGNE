"""Retained SAGE post-wash-reference AbsoluteRUL experiment."""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from . import support
from .constants import TARGET, REFERENCE, ELIGIBLE

class ReferenceDataset(Dataset):
    def __init__(self, sequence, label, age, context, valid, reference, metadata):
        self.sequence = torch.as_tensor(sequence, dtype=torch.float32)
        self.label = torch.as_tensor(label, dtype=torch.float32)
        self.age = torch.as_tensor(age, dtype=torch.float32)
        self.context = torch.as_tensor(context, dtype=torch.float32)
        self.valid = torch.as_tensor(valid, dtype=torch.bool)
        self.reference = torch.as_tensor(reference, dtype=torch.float32)
        self.anchor_index = torch.arange(len(self.label), dtype=torch.long)
        for _, group in metadata.groupby("segment_id", sort=False):
            indices = group.sort_values("observation_datetime").index.to_numpy()
            self.anchor_index[indices] = int(indices[0])

    def __len__(self):
        return len(self.label)

    def __getitem__(self, index):
        anchor = int(self.anchor_index[index])
        return (
            self.sequence[index], self.label[index], self.age[index],
            self.context[index], self.valid[index], self.reference[index],
            self.sequence[anchor], self.age[anchor], self.context[anchor],
            self.valid[anchor],
        )


class PairedReferenceDataset(ReferenceDataset):
    """Current and lagged endpoints from the same segment for an H1 loss."""

    def __init__(
        self, sequence, label, age, context, valid, reference, metadata,
        pair_gap, long_pair_gap=0,
    ):
        super().__init__(
            sequence, label, age, context, valid, reference, metadata
        )
        self.previous, self.delta_days, self.has_pair = self._build_pairs(
            metadata, pair_gap
        )
        self.long_pair_gap = int(long_pair_gap)
        if self.long_pair_gap > 0:
            (
                self.long_previous,
                self.long_delta_days,
                self.long_has_pair,
            ) = self._build_pairs(metadata, self.long_pair_gap)

    def _build_pairs(self, metadata, pair_gap):
        previous = torch.arange(len(self.label), dtype=torch.long)
        delta_days = torch.ones(len(self.label), dtype=torch.float32)
        has_pair = torch.zeros(len(self.label), dtype=torch.bool)
        for _, group in metadata.groupby("segment_id", sort=False):
            indices = group.sort_values("observation_datetime").index.to_numpy()
            for position in range(pair_gap, len(indices)):
                current = int(indices[position])
                prior = int(indices[position - pair_gap])
                delta = (
                    pd.Timestamp(metadata.loc[current, "observation_datetime"])
                    - pd.Timestamp(metadata.loc[prior, "observation_datetime"])
                ).total_seconds() / 86400.0
                if delta > 0:
                    previous[current] = prior
                    delta_days[current] = float(delta)
                    has_pair[current] = True
        return previous, delta_days, has_pair

    def __getitem__(self, index):
        current = super().__getitem__(index)
        previous = super().__getitem__(int(self.previous[index]))
        result = (
            *current, *previous, self.delta_days[index], self.has_pair[index]
        )
        if self.long_pair_gap > 0:
            long_previous = super().__getitem__(int(self.long_previous[index]))
            result = (
                *result,
                *long_previous,
                self.long_delta_days[index],
                self.long_has_pair[index],
            )
        return result


def robust_standard_deviation(values):
    """Training-only robust scale, consistent with a Gaussian IQR."""
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        raise ValueError("Cannot estimate a robust scale from no finite values")
    q1, q3 = np.quantile(values, [0.25, 0.75])
    scale = float((q3 - q1) / 1.3489795003921634)
    return max(scale, np.finfo(np.float32).eps)


def sobolev_scales(dataset):
    paired = dataset.has_pair.numpy()
    if not paired.any():
        raise ValueError("No within-segment endpoint pairs for Sobolev training")
    labels = dataset.label.numpy()
    previous = dataset.previous.numpy()
    delta = dataset.delta_days.numpy()
    rates = (labels[paired] - labels[previous[paired]]) / delta[paired]
    result = {
        "level": robust_standard_deviation(labels),
        "rate": robust_standard_deviation(rates),
        "pairs": int(paired.sum()),
    }
    if dataset.long_pair_gap > 0:
        long_paired = dataset.long_has_pair.numpy()
        long_previous = dataset.long_previous.numpy()
        long_delta = dataset.long_delta_days.numpy()
        long_rates = (
            labels[long_paired] - labels[long_previous[long_paired]]
        ) / long_delta[long_paired]
        result.update({
            "long_rate": robust_standard_deviation(long_rates),
            "long_pairs": int(long_paired.sum()),
        })
    return result



def relative_decay_initialization(arrays, relative_time_index=0):
    """Training-only EGT decline slope in normalized physical units."""
    label = np.asarray(arrays[1], dtype=np.float64)
    context = np.asarray(arrays[3], dtype=np.float64)
    reference = np.asarray(arrays[5], dtype=np.float64)
    relative_time = context[:, -1, relative_time_index]
    residual = label - reference
    centered_time = relative_time - relative_time.mean()
    denominator = float(np.dot(centered_time, centered_time))
    if denominator <= np.finfo(np.float64).eps:
        return 0.0
    slope = float(
        np.dot(centered_time, residual - residual.mean()) / denominator
    )
    return max(-slope, 0.0)


def patch_quality_decay_initialization(arrays, patch_size, patch_stride):
    """Training-only anchored decline per unit effective patch quality."""
    label = np.asarray(arrays[1], dtype=np.float64)
    valid = torch.as_tensor(arrays[4], dtype=torch.float32)
    reference = np.asarray(arrays[5], dtype=np.float64)
    patch_quality = (
        valid.unfold(1, patch_size, patch_stride)
        .mean(dim=-1)
        .mean(dim=-1)
        .numpy()
        .astype(np.float64)
    )
    denominator = float(np.dot(patch_quality, patch_quality))
    if denominator <= np.finfo(np.float64).eps:
        return 0.0
    decay = float(np.dot(patch_quality, reference - label) / denominator)
    return max(decay, 0.0)


def load_frame(path):
    frame = support.load_full_frame(path)
    required = {
        REFERENCE, "wash_post_egtm_datetime", "after_supervision_start",
        "interval_starts_after_wash",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing post-wash reference columns: {sorted(missing)}")
    frame["wash_post_egtm_datetime"] = pd.to_datetime(
        frame["wash_post_egtm_datetime"], errors="coerce"
    )
    frame[REFERENCE] = pd.to_numeric(frame[REFERENCE], errors="coerce")
    frame["days_since_postwash_reference"] = (
        (
            pd.to_datetime(frame["observation_datetime"])
            - frame["wash_post_egtm_datetime"]
        ).dt.total_seconds()
        / 86400.0
    ).clip(lower=0.0)
    frame[ELIGIBLE] = (
        frame[REFERENCE].notna()
        & frame["wash_post_egtm_datetime"].notna()
        & frame["interval_starts_after_wash"].astype(bool)
        & frame["after_supervision_start"].astype(bool)
        & (
            pd.to_datetime(frame["observation_datetime"])
            >= frame["wash_post_egtm_datetime"]
        )
    )
    eligible_engines = set(frame.loc[frame[ELIGIBLE], "physical_engine_id"])
    return frame[frame["physical_engine_id"].isin(eligible_engines)].copy()


def _engine_balance_features(frame, engines):
    """Return robust engine-level attributes used only to construct folds."""
    engines = np.asarray(sorted(map(str, engines)), dtype=object)
    endpoint = frame[
        frame[ELIGIBLE]
        & frame["physical_engine_id"].astype(str).isin(set(engines))
    ].copy()
    endpoint["physical_engine_id"] = endpoint["physical_engine_id"].astype(str)
    rows = []
    for engine, group in endpoint.groupby("physical_engine_id", sort=True):
        row = {
            "physical_engine_id": engine,
            "log_endpoint_rows": np.log1p(len(group)),
            "log_segments": np.log1p(group["segment_id"].nunique()),
            "wash_post_egtm": group[REFERENCE].median(),
            "days_since_install": group["days_since_install"].median(),
            "prior_wash_count": group["prior_wash_count"].median(),
            "fraction_below_40c": (group[TARGET] <= 40.0).mean(),
            "fraction_below_30c": (group[TARGET] <= 30.0).mean(),
            "fraction_below_20c": (group[TARGET] <= 20.0).mean(),
        }
        for sensor in support.SENSORS:
            row[f"sensor_median__{sensor}"] = group[sensor].median()
        rows.append(row)
    table = pd.DataFrame(rows).set_index("physical_engine_id").reindex(engines)
    if table.isna().all(axis=1).any():
        missing = table.index[table.isna().all(axis=1)].tolist()
        raise ValueError(f"No eligible endpoints for engines: {missing}")
    table = table.apply(lambda column: column.fillna(column.median()))
    values = table.to_numpy(dtype=np.float64)
    median = np.median(values, axis=0)
    scale = np.quantile(values, 0.75, axis=0) - np.quantile(
        values, 0.25, axis=0
    )
    standard_deviation = values.std(axis=0)
    scale = np.where(scale > 1e-9, scale, np.maximum(standard_deviation, 1.0))
    standardized = (values - median[None, :]) / scale[None, :]
    standardized -= standardized.mean(axis=0, keepdims=True)
    # Treat the sensor-median block and three threshold-prevalence columns as
    # attribute groups rather than letting their column counts dominate.
    columns = list(table.columns)
    sensor_columns = np.asarray([
        column.startswith("sensor_median__") for column in columns
    ])
    threshold_columns = np.asarray([
        column.startswith("fraction_below_") for column in columns
    ])
    standardized[:, sensor_columns] /= np.sqrt(max(sensor_columns.sum(), 1))
    standardized[:, threshold_columns] /= np.sqrt(
        max(threshold_columns.sum(), 1)
    )
    return engines, standardized, table


def attribute_balanced_engine_folds(frame, engines, n_splits, seed):
    """Build deterministic equal-size folds with balanced engine attributes."""
    engines, features, raw = _engine_balance_features(frame, engines)
    count = len(engines)
    if not 2 <= n_splits <= count:
        raise ValueError("attribute-balanced folds require 2 <= folds <= engines")
    base, remainder = divmod(count, n_splits)
    sizes = [base + int(index < remainder) for index in range(n_splits)]
    labels = np.concatenate([
        np.full(size, fold, dtype=np.int64)
        for fold, size in enumerate(sizes)
    ])
    rng = np.random.default_rng(seed)

    def objective(assignment):
        means = np.stack([
            features[assignment == fold].mean(axis=0)
            for fold in range(n_splits)
        ])
        return float(np.mean(np.square(means)))

    best_assignment, best_objective = None, float("inf")
    for _ in range(16):
        assignment = labels.copy()
        rng.shuffle(assignment)
        score = objective(assignment)
        for _ in range(1500):
            first, second = rng.integers(0, count, size=2)
            if assignment[first] == assignment[second]:
                continue
            assignment[first], assignment[second] = (
                assignment[second], assignment[first]
            )
            candidate = objective(assignment)
            if candidate <= score:
                score = candidate
            else:
                assignment[first], assignment[second] = (
                    assignment[second], assignment[first]
                )
        if score < best_objective:
            best_assignment = assignment.copy()
            best_objective = score
    folds, audit = [], {
        "objective": best_objective,
        "attributes": list(raw.columns),
        "folds": [],
    }
    for fold in range(n_splits):
        test_index = np.flatnonzero(best_assignment == fold)
        train_index = np.flatnonzero(best_assignment != fold)
        folds.append((train_index, test_index))
        audit["folds"].append({
            "fold": fold + 1,
            "engines": engines[test_index].tolist(),
            "attribute_means": {
                column: float(value)
                for column, value in raw.iloc[test_index].mean().items()
            },
        })
    return folds, audit


def build_windows(frame, engines, scaler, clock, window):
    arrays = support.build_windows(
        frame,
        engines,
        scaler,
        clock,
        TARGET,
        window,
        endpoint_eligible_column=ELIGIBLE,
    )
    metadata = arrays[5]
    keys = ["segment_id", "physical_engine_id", "observation_index"]
    reference_table = frame[keys + [REFERENCE]].copy()
    reference_table["physical_engine_id"] = reference_table[
        "physical_engine_id"
    ].astype(str)
    aligned = metadata[keys].copy()
    aligned["physical_engine_id"] = aligned["physical_engine_id"].astype(str)
    aligned = aligned.merge(reference_table, on=keys, how="left", validate="one_to_one")
    if aligned[REFERENCE].isna().any():
        raise RuntimeError("Post-wash reference alignment produced missing values")
    reference = aligned[REFERENCE].to_numpy(dtype=np.float32) / scaler.target_scale
    metadata = metadata.copy()
    metadata[REFERENCE] = aligned[REFERENCE].to_numpy(dtype=np.float64)
    return (*arrays[:5], reference, metadata)
