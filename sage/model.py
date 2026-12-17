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

class PostWashReferenceMargin(nn.Module):
    """AbsoluteRUL encoder with the retained bounded post-wash decay head."""

    def __init__(
        self,
        args,
        relative_decay_init=0.0,
        patch_quality_decay_init=0.0,
    ):
        super().__init__()
        self.encoder = support.AbsoluteRUL(
            num_sensors=len(support.SENSORS),
            temporal_patch_size=args.patch_size,
            temporal_patch_stride=args.patch_stride,
            hidden_dim=args.hidden_dim,
            depth=args.depth,
            num_heads=args.num_heads,
            dropout=args.dropout,
            exposure_dim=(
                0
                if args.no_wash_context
                else len(support.WASH_CONTEXT)
                + int(
                    args.anchored_reference_rate_head
                    or args.anchored_residual_difference_head
                )
            ),
            readout="current",
            difference_embedding=False,
            output_mode="quality",
            output_activation="softplus",
            distribution_kernel=args.trend_separation,
        )
        feature_dim = self.encoder.attention_dim
        self.residual_norm = nn.LayerNorm(feature_dim + 1)
        self.residual_head = nn.Linear(feature_dim + 1, 1)
        # At initialization, prediction equals the measured post-wash margin.
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        self.cmapss_quality_gate = bool(args.cmapss_quality_gate)
        self.relative_slope_quality_gate = bool(
            args.relative_slope_quality_gate
        )
        self.relative_time_decay = bool(args.relative_time_decay)
        self.bounded_relative_decay_gate = bool(
            args.bounded_relative_decay_gate
        )
        self.anchored_reference_rate_head = bool(
            args.anchored_reference_rate_head
        )
        self.anchored_residual_difference_head = bool(
            args.anchored_residual_difference_head
        )
        self.adaptive_relative_slope = bool(args.adaptive_relative_slope)
        self.contextual_relative_slope = bool(args.contextual_relative_slope)
        self.patch_quality_gate = bool(args.patch_quality_gate)
        if sum([
            self.cmapss_quality_gate,
            self.relative_slope_quality_gate,
            self.relative_time_decay,
            self.bounded_relative_decay_gate,
            self.anchored_reference_rate_head,
            self.anchored_residual_difference_head,
            self.adaptive_relative_slope,
            self.contextual_relative_slope,
            self.patch_quality_gate,
        ]) > 1:
            raise ValueError("Select only one output-head variant")
        if self.cmapss_quality_gate:
            if args.no_wash_context:
                raise ValueError(
                    "C-MAPSS quality gate requires days_since_interval_start"
                )
            # These are the same non-negative parameterizations and initial
            # values as the retained C-MAPSS AbsoluteRUL quality head. The only
            # added clock is normalized time since the retained interval start.
            self.absolute_decay_raw = nn.Parameter(torch.tensor(0.0))
            self.relative_decay_raw = nn.Parameter(torch.tensor(0.0))
            self.coverage_decay_raw = nn.Parameter(torch.tensor(0.0))
            self.gate_exponent_raw = nn.Parameter(torch.tensor(0.5413))
        else:
            self.register_parameter("absolute_decay_raw", None)
            self.register_parameter("relative_decay_raw", None)
            self.register_parameter("coverage_decay_raw", None)
            self.register_parameter("gate_exponent_raw", None)
        if (
            self.relative_slope_quality_gate
            or self.relative_time_decay
            or self.bounded_relative_decay_gate
            or self.anchored_reference_rate_head
            or self.anchored_residual_difference_head
        ):
            if args.no_wash_context:
                raise ValueError(
                    "relative-time decline requires interval-relative time"
                )
            initial_decay = max(float(relative_decay_init), 0.0)
            if (
                self.bounded_relative_decay_gate
                or self.anchored_reference_rate_head
                or self.anchored_residual_difference_head
            ):
                # The gate starts at 0.5, so doubling the global scale makes
                # the initial effective correction identical to simple slope.
                initial_decay *= 2.0
            self.relative_decay_root = nn.Parameter(
                torch.tensor(initial_decay ** 0.5)
            )
            if self.relative_slope_quality_gate:
                self.hybrid_gate_exponent_raw = nn.Parameter(
                    torch.tensor(0.5413)
                )
            else:
                self.register_parameter("hybrid_gate_exponent_raw", None)
        else:
            self.register_parameter("relative_decay_root", None)
            self.register_parameter("hybrid_gate_exponent_raw", None)
        if (
            self.bounded_relative_decay_gate
            or self.anchored_reference_rate_head
            or self.anchored_residual_difference_head
        ):
            gate_input_dim = len(support.SENSORS) + 2
            gate_hidden_dim = max(len(support.SENSORS), 8)
            self.decay_gate_norm = nn.LayerNorm(gate_input_dim)
            self.decay_gate_head = nn.Sequential(
                nn.Linear(gate_input_dim, gate_hidden_dim),
                nn.GELU(),
                nn.Linear(gate_hidden_dim, 1),
            )
            nn.init.zeros_(self.decay_gate_head[-1].weight)
            nn.init.zeros_(self.decay_gate_head[-1].bias)
        else:
            self.decay_gate_norm = None
            self.decay_gate_head = None
        if self.adaptive_relative_slope:
            if args.no_wash_context:
                raise ValueError(
                    "adaptive relative slope requires interval-relative time"
                )
            self.adaptive_slope_head = nn.Linear(feature_dim + 1, 1)
            nn.init.zeros_(self.adaptive_slope_head.weight)
            initial_slope = torch.tensor(
                max(float(relative_decay_init), torch.finfo(torch.float32).eps)
            )
            initial_slope_logit = self._inverse_softplus(initial_slope)
            nn.init.constant_(
                self.adaptive_slope_head.bias,
                float(initial_slope_logit.item()),
            )
        else:
            self.adaptive_slope_head = None
        if self.contextual_relative_slope:
            if args.no_wash_context:
                raise ValueError(
                    "contextual relative slope requires wash context"
                )
            # Condition the decline rate on health and maintenance context.
            # Relative interval time is excluded because it already multiplies
            # this rate in the output equation.
            slope_input_dim = feature_dim + 4
            slope_hidden_dim = max(feature_dim // 2, 8)
            self.contextual_slope_norm = nn.LayerNorm(slope_input_dim)
            self.contextual_slope_head = nn.Sequential(
                nn.Linear(slope_input_dim, slope_hidden_dim),
                nn.GELU(),
                nn.Linear(slope_hidden_dim, 1),
            )
            nn.init.zeros_(self.contextual_slope_head[-1].weight)
            initial_slope = torch.tensor(
                max(float(relative_decay_init), torch.finfo(torch.float32).eps)
            )
            initial_slope_logit = self._inverse_softplus(initial_slope)
            nn.init.constant_(
                self.contextual_slope_head[-1].bias,
                float(initial_slope_logit.item()),
            )
        else:
            self.contextual_slope_norm = None
            self.contextual_slope_head = None
        if self.patch_quality_gate:
            self.patch_quality_decay_root = nn.Parameter(torch.tensor(
                max(float(patch_quality_decay_init), 0.0) ** 0.5
            ))
            # softplus(0.5413) is approximately one, so the gate starts as q.
            self.patch_quality_exponent_raw = nn.Parameter(torch.tensor(0.5413))
        else:
            self.register_parameter("patch_quality_decay_root", None)
            self.register_parameter("patch_quality_exponent_raw", None)

    @staticmethod
    def _inverse_softplus(value):
        value = value.clamp_min(torch.finfo(value.dtype).eps)
        return value + torch.log(-torch.expm1(-value))

    def _quality_gated_prediction(
        self,
        residual,
        reference,
        current_age,
        relative_time,
        window_coverage,
    ):
        prior_logit = (
            self._inverse_softplus(reference)
            - F.softplus(self.absolute_decay_raw) * current_age
            - F.softplus(self.relative_decay_raw) * relative_time
            - F.softplus(self.coverage_decay_raw) * window_coverage
        )
        gate_exponent = F.softplus(self.gate_exponent_raw) + 1e-3
        quality = window_coverage.clamp(1e-6, 1.0).pow(gate_exponent)
        prediction = F.softplus(prior_logit + quality * residual)
        return prediction, F.softplus(prior_logit), quality

    def _effective_patch_quality(self, valid_cycle_mask):
        patch_valid_fraction = valid_cycle_mask.unfold(
            1,
            self.encoder.temporal_patch_size,
            self.encoder.temporal_patch_stride,
        ).float().mean(dim=-1)
        return patch_valid_fraction.mean(dim=-1)

    @staticmethod
    def _window_sensor_trend(sequence, valid_cycle_mask):
        """Least-squares sensor trend over normalized valid-history time."""
        mask = valid_cycle_mask.to(sequence.dtype)
        count = mask.sum(dim=1).clamp_min(1.0)
        rank = (mask.cumsum(dim=1) - 1.0).clamp_min(0.0)
        relative = rank / (count[:, None] - 1.0).clamp_min(1.0)
        relative = relative * mask
        time_mean = relative.sum(dim=1) / count
        sensor_mean = (
            sequence * mask[:, None, :]
        ).sum(dim=-1) / count[:, None]
        centered_time = (relative - time_mean[:, None]) * mask
        centered_sensor = (
            sequence - sensor_mean[:, :, None]
        ) * mask[:, None, :]
        numerator = (
            centered_sensor * centered_time[:, None, :]
        ).sum(dim=-1)
        denominator = centered_time.square().sum(dim=-1).clamp_min(1e-6)
        trend = numerator / denominator[:, None]
        return trend * (count > 1)[:, None].to(trend.dtype)

    def forward(
        self,
        sequence,
        age,
        context,
        valid,
        reference,
        anchor_sequence=None,
        anchor_age=None,
        anchor_context=None,
        anchor_valid=None,
        return_slope=False,
    ):
        feature, current_age, current_context, window_coverage = self.encoder(
            sequence, age, context, valid, return_feature=True
        )
        residual_input = torch.cat([feature, reference[:, None]], dim=-1)
        residual = self.residual_head(
            self.residual_norm(residual_input)
        ).squeeze(-1)
        if self.cmapss_quality_gate:
            relative_time = current_context[:, 0].clamp_min(0.0)
            prediction, _, _ = self._quality_gated_prediction(
                residual,
                reference,
                current_age,
                relative_time,
                window_coverage,
            )
            return prediction
        if self.relative_slope_quality_gate:
            relative_time = current_context[:, 0].clamp_min(0.0)
            gate_exponent = (
                F.softplus(self.hybrid_gate_exponent_raw) + 1e-3
            )
            quality = window_coverage.clamp(1e-6, 1.0).pow(gate_exponent)
            return (
                reference
                - self.relative_decay_root.square() * relative_time
                + quality * residual
            )
        if self.relative_time_decay:
            relative_time = current_context[:, 0].clamp_min(0.0)
            return (
                reference
                - self.relative_decay_root.square() * relative_time
                + residual
            )
        if self.bounded_relative_decay_gate:
            relative_time = current_context[:, 0].clamp_min(0.0)
            wash_count = current_context[:, 1].clamp_min(0.0)
            patch_quality = self._effective_patch_quality(valid)
            sensor_trend = self._window_sensor_trend(sequence, valid)
            gate_input = torch.cat([
                sensor_trend,
                wash_count[:, None],
                patch_quality[:, None],
            ], dim=-1)
            decay_gate = torch.sigmoid(
                self.decay_gate_head(
                    self.decay_gate_norm(gate_input)
                ).squeeze(-1)
            )
            effective_decay = self.relative_decay_root.square() * decay_gate
            prediction = reference - effective_decay * relative_time + residual
            if return_slope:
                return prediction, effective_decay
            return prediction
        if self.anchored_reference_rate_head:
            # The fourth context coordinate uses the same training-only clock
            # scale as the model input and starts exactly at the timestamp of
            # the observed post-wash margin reference.  Both the degradation
            # prior and sensor correction are rates, so their accumulated
            # contribution is exactly zero at that reference timestamp.
            time_from_reference = current_context[:, 3].clamp_min(0.0)
            wash_count = current_context[:, 1].clamp_min(0.0)
            patch_quality = self._effective_patch_quality(valid)
            sensor_trend = self._window_sensor_trend(sequence, valid)
            gate_input = torch.cat([
                sensor_trend,
                wash_count[:, None],
                patch_quality[:, None],
            ], dim=-1)
            decay_gate = torch.sigmoid(
                self.decay_gate_head(
                    self.decay_gate_norm(gate_input)
                ).squeeze(-1)
            )
            effective_decay = self.relative_decay_root.square() * decay_gate
            prediction = reference + time_from_reference * (
                residual - effective_decay
            )
            if return_slope:
                return prediction, effective_decay
            return prediction
        if self.anchored_residual_difference_head:
            if any(
                item is None
                for item in (
                    anchor_sequence,
                    anchor_age,
                    anchor_context,
                    anchor_valid,
                )
            ):
                raise ValueError("Anchored residual difference needs anchor history")
            anchor_feature, _, _, _ = self.encoder(
                anchor_sequence,
                anchor_age,
                anchor_context,
                anchor_valid,
                return_feature=True,
            )
            anchor_input = torch.cat([anchor_feature, reference[:, None]], dim=-1)
            anchor_residual = self.residual_head(
                self.residual_norm(anchor_input)
            ).squeeze(-1)
            time_from_reference = current_context[:, 3].clamp_min(0.0)
            wash_count = current_context[:, 1].clamp_min(0.0)
            patch_quality = self._effective_patch_quality(valid)
            sensor_trend = self._window_sensor_trend(sequence, valid)
            gate_input = torch.cat([
                sensor_trend,
                wash_count[:, None],
                patch_quality[:, None],
            ], dim=-1)
            decay_gate = torch.sigmoid(
                self.decay_gate_head(
                    self.decay_gate_norm(gate_input)
                ).squeeze(-1)
            )
            effective_decay = self.relative_decay_root.square() * decay_gate
            prediction = (
                reference
                - effective_decay * time_from_reference
                + residual
                - anchor_residual
            )
            if return_slope:
                return prediction, effective_decay
            return prediction
        if self.adaptive_relative_slope:
            relative_time = current_context[:, 0].clamp_min(0.0)
            adaptive_slope = F.softplus(
                self.adaptive_slope_head(
                    self.residual_norm(residual_input)
                ).squeeze(-1)
            )
            prediction = reference - adaptive_slope * relative_time + residual
            if return_slope:
                return prediction, adaptive_slope
            return prediction
        if self.contextual_relative_slope:
            relative_time = current_context[:, 0].clamp_min(0.0)
            slope_input = torch.cat([
                feature,
                reference[:, None],
                current_age[:, None],
                current_context[:, 1:],
            ], dim=-1)
            contextual_slope = F.softplus(
                self.contextual_slope_head(
                    self.contextual_slope_norm(slope_input)
                ).squeeze(-1)
            )
            prediction = reference - contextual_slope * relative_time + residual
            if return_slope:
                return prediction, contextual_slope
            return prediction
        if self.patch_quality_gate:
            patch_quality = self._effective_patch_quality(valid)
            gate_exponent = (
                F.softplus(self.patch_quality_exponent_raw) + 1e-3
            )
            residual_quality = patch_quality.clamp(1e-6, 1.0).pow(
                gate_exponent
            )
            prediction = (
                reference
                - self.patch_quality_decay_root.square() * patch_quality
                + residual_quality * residual
            )
            return prediction
        prediction = reference + residual
        if return_slope:
            return prediction, prediction.new_full(prediction.shape, float("nan"))
        return prediction
