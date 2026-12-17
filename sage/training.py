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

from .data import ReferenceDataset, PairedReferenceDataset

def make_loader(
    arrays, metadata, batch_size, train, seed, pin_memory, sobolev_gap=0,
    long_sobolev_gap=0,
):
    dataset = (
        PairedReferenceDataset(
            *arrays, metadata, sobolev_gap, long_sobolev_gap
        )
        if train and sobolev_gap > 0
        else ReferenceDataset(*arrays, metadata)
    )
    if train:
        generator = torch.Generator().manual_seed(seed)
        sampler = WeightedRandomSampler(
            torch.as_tensor(support.sampling_weights(metadata), dtype=torch.double),
            num_samples=len(dataset),
            replacement=True,
            generator=generator,
        )
        return DataLoader(
            dataset, batch_size=batch_size, sampler=sampler,
            num_workers=0, pin_memory=pin_memory,
        )
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=pin_memory,
    )


def train_epoch(model, loader, optimizer, device, scales=None):
    model.train()
    total = level_total = rate_total = 0.0
    count = 0
    for batch in loader:
        (
            sequence, label, age, context, valid, reference,
            anchor_sequence, anchor_age, anchor_context, anchor_valid,
        ) = batch[:10]
        sequence = sequence.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)
        age = age.to(device, non_blocking=True)
        context = context.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)
        reference = reference.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(
            sequence,
            age,
            context,
            valid,
            reference,
            anchor_sequence.to(device, non_blocking=True),
            anchor_age.to(device, non_blocking=True),
            anchor_context.to(device, non_blocking=True),
            anchor_valid.to(device, non_blocking=True),
        )
        if scales is None:
            level_loss = F.mse_loss(prediction, label)
            rate_loss = prediction.new_zeros(())
            loss = level_loss
        else:
            (
                previous_sequence, previous_label, previous_age,
                previous_context, previous_valid, previous_reference,
                previous_anchor_sequence, previous_anchor_age,
                previous_anchor_context, previous_anchor_valid,
            ) = batch[10:20]
            delta_days, has_pair = batch[20:22]
            previous_prediction = model(
                previous_sequence.to(device, non_blocking=True),
                previous_age.to(device, non_blocking=True),
                previous_context.to(device, non_blocking=True),
                previous_valid.to(device, non_blocking=True),
                previous_reference.to(device, non_blocking=True),
                previous_anchor_sequence.to(device, non_blocking=True),
                previous_anchor_age.to(device, non_blocking=True),
                previous_anchor_context.to(device, non_blocking=True),
                previous_anchor_valid.to(device, non_blocking=True),
            )
            previous_label = previous_label.to(device, non_blocking=True)
            delta_days = delta_days.to(device, non_blocking=True)
            has_pair = has_pair.to(device, non_blocking=True)
            current_level = ((prediction - label) / scales["level"]).square().mean()
            if has_pair.any():
                previous_level = (
                    (previous_prediction[has_pair] - previous_label[has_pair])
                    / scales["level"]
                ).square().mean()
                level_loss = 0.5 * (current_level + previous_level)
                predicted_rate = (
                    prediction[has_pair] - previous_prediction[has_pair]
                ) / delta_days[has_pair]
                target_rate = (
                    label[has_pair] - previous_label[has_pair]
                ) / delta_days[has_pair]
                rate_loss = (
                    (predicted_rate - target_rate) / scales["rate"]
                ).square().mean()
            else:
                level_loss = current_level
                rate_loss = prediction.new_zeros(())
            if "long_rate" in scales:
                (
                    long_sequence, long_label, long_age,
                    long_context, long_valid, long_reference,
                    long_anchor_sequence, long_anchor_age,
                    long_anchor_context, long_anchor_valid,
                ) = batch[22:32]
                long_delta_days, long_has_pair = batch[32:34]
                long_has_pair = long_has_pair.to(device, non_blocking=True)
                if long_has_pair.any():
                    long_prediction = model(
                        long_sequence.to(device, non_blocking=True),
                        long_age.to(device, non_blocking=True),
                        long_context.to(device, non_blocking=True),
                        long_valid.to(device, non_blocking=True),
                        long_reference.to(device, non_blocking=True),
                        long_anchor_sequence.to(device, non_blocking=True),
                        long_anchor_age.to(device, non_blocking=True),
                        long_anchor_context.to(device, non_blocking=True),
                        long_anchor_valid.to(device, non_blocking=True),
                    )
                    long_label = long_label.to(device, non_blocking=True)
                    long_delta_days = long_delta_days.to(
                        device, non_blocking=True
                    )
                    predicted_long_rate = (
                        prediction[long_has_pair]
                        - long_prediction[long_has_pair]
                    ) / long_delta_days[long_has_pair]
                    target_long_rate = (
                        label[long_has_pair] - long_label[long_has_pair]
                    ) / long_delta_days[long_has_pair]
                    rate_loss = rate_loss + (
                        (predicted_long_rate - target_long_rate)
                        / scales["long_rate"]
                    ).square().mean()
            loss = level_loss + rate_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += float(loss.item()) * len(label)
        level_total += float(level_loss.item()) * len(label)
        rate_total += float(rate_loss.item()) * len(label)
        count += len(label)
    return {
        "total": total / count,
        "level": level_total / count,
        "rate": rate_total / count,
    }


@torch.no_grad()
def evaluate(model, loader, device, scale, metadata):
    model.eval()
    predictions = []
    targets = []
    for batch in loader:
        (
            sequence, label, age, context, valid, reference,
            anchor_sequence, anchor_age, anchor_context, anchor_valid,
        ) = batch[:10]
        output = model(
            sequence.to(device), age.to(device), context.to(device),
            valid.to(device), reference.to(device),
            anchor_sequence.to(device), anchor_age.to(device),
            anchor_context.to(device), anchor_valid.to(device),
        )
        predictions.append(output.cpu().numpy())
        targets.append(label.numpy())
    prediction = np.concatenate(predictions) * scale
    target = np.concatenate(targets) * scale
    metrics = support.margin_metrics(prediction, target, metadata)
    return metrics, prediction, target


@torch.no_grad()
def adaptive_slopes(model, loader, device, scale, renewal_days):
    model.eval()
    values = []
    for batch in loader:
        (
            sequence, _, age, context, valid, reference,
            anchor_sequence, anchor_age, anchor_context, anchor_valid,
        ) = batch[:10]
        _, slope = model(
            sequence.to(device), age.to(device), context.to(device),
            valid.to(device), reference.to(device),
            anchor_sequence.to(device), anchor_age.to(device),
            anchor_context.to(device), anchor_valid.to(device),
            return_slope=True,
        )
        values.append(slope.cpu().numpy())
    normalized = np.concatenate(values)
    return normalized * scale / renewal_days
