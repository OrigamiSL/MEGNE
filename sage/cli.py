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

from .data import load_frame, attribute_balanced_engine_folds


ROOT = Path(__file__).resolve().parents[1]

def main(parser_only=False, argv=None):
    parser = argparse.ArgumentParser(
        description="Predict EGT margin using a known post-wash margin reference"
    )
    parser.add_argument(
        "--csv",
        default=str(ROOT / "data" / "case" / "original.csv.gz"),
    )
    parser.add_argument(
        "--extra-sensors",
        nargs="*",
        default=[],
        help="Additional numeric sensor columns already present in --csv.",
    )
    parser.add_argument(
        "--attribute-balanced-folds",
        action="store_true",
        help=(
            "Balance physical-engine folds by history size, maintenance "
            "context, threshold prevalence, and sensor baselines. Apply the "
            "same engine-level procedure to the inner validation split."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(
            ROOT
            / "outputs"
            / "SAGE_EGT_Margin_PostWashReference_TrendSeparation_Overlap5_MultiSobolev5_50_BoundedDecayGate_40c"
        ),
    )
    parser.add_argument("--window", type=int, default=200)
    parser.add_argument("--patch-size", type=int, default=10)
    parser.add_argument(
        "--patch-stride", type=int, default=5,
        help="Temporal patch stride; the retained model uses overlapping patches.",
    )
    parser.add_argument(
        "--sobolev-gap", type=int, default=5,
        help=(
            "If positive, add a scale-normalized first-order error loss between "
            "same-segment endpoints this many observations apart."
        ),
    )
    parser.add_argument(
        "--long-sobolev-gap", type=int, default=50,
        help=(
            "Optional second same-segment endpoint gap for a normalized "
            "long-horizon rate loss; requires --sobolev-gap > 0."
        ),
    )
    parser.add_argument(
        "--cmapss-quality-gate",
        action="store_true",
        help=(
            "Use the C-MAPSS AbsoluteRUL output structure: an absolute-age, "
            "relative-time and coverage decay prior plus a coverage-gated "
            "sensor residual."
        ),
    )
    parser.add_argument(
        "--relative-slope-quality-gate",
        action="store_true",
        help=(
            "Use an additive non-negative relative-time decline in EGT units "
            "and the C-MAPSS coverage gate on the sensor residual."
        ),
    )
    parser.add_argument(
        "--relative-time-decay",
        action="store_true",
        help=(
            "Use one learned non-negative decline coefficient on normalized "
            "days since interval start, without gating the sensor residual."
        ),
    )
    parser.add_argument(
        "--bounded-relative-decay-gate",
        dest="bounded_relative_decay_gate",
        action="store_true",
        help=(
            "Attenuate the global non-negative relative-time decay with a "
            "0-to-1 gate conditioned on low-frequency sensor trends, wash "
            "count, and effective patch quality; never gate the residual."
        ),
    )
    parser.add_argument(
        "--no-bounded-relative-decay-gate",
        dest="bounded_relative_decay_gate",
        action="store_false",
        help="Disable the retained bounded relative-time decay gate.",
    )
    parser.set_defaults(bounded_relative_decay_gate=True)
    parser.add_argument(
        "--anchored-reference-rate-head",
        action="store_true",
        help=(
            "Anchor the prediction exactly at wash_post_egtm_datetime and "
            "predict the subsequent signed average change rate. This retains "
            "the bounded evidence-activated decline prior while expressing "
            "the sensor residual as a rate accumulated from the same origin."
        ),
    )
    parser.add_argument(
        "--anchored-residual-difference-head",
        action="store_true",
        help=(
            "Keep the bounded post-wash decline and express the sensor "
            "correction as current residual minus the residual at the first "
            "causally available post-wash endpoint."
        ),
    )
    parser.add_argument(
        "--adaptive-relative-slope",
        action="store_true",
        help=(
            "Predict a non-negative sample-specific EGT decline slope from "
            "the sensor feature and post-wash reference; do not coverage-gate "
            "the residual."
        ),
    )
    parser.add_argument(
        "--contextual-relative-slope",
        action="store_true",
        help=(
            "Predict a non-negative EGT decline slope with a small MLP that "
            "explicitly reads the sensor feature, post-wash reference, absolute "
            "engine age, cumulative wash count, and wash-start indicator. The "
            "sensor residual is not quality-gated."
        ),
    )
    parser.add_argument(
        "--patch-quality-gate",
        action="store_true",
        help=(
            "Use only effective non-padding patch mass as an explicit margin "
            "decline prior and as the quality gate on the sensor residual."
        ),
    )
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help=(
            "Seed used only for outer/inner physical-engine partitions. "
            "Set it to one fixed value when repeating each fold with "
            "different optimization seeds. The default preserves the old "
            "behavior by reusing --seed."
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--resume-completed-folds",
        action="store_true",
        help=(
            "Reuse fold predictions and metrics when both files already exist; "
            "intended only for resuming an interrupted identical run."
        ),
    )
    parser.add_argument("--no-wash-context", action="store_true")
    parser.add_argument(
        "--trend-separation",
        dest="trend_separation",
        action="store_true",
        help=(
            "Enable the AbsoluteRUL patch-distribution trend kernel: raw "
            "means/scales bypass LayerNorm and modify causal attention through "
            "direction, Wasserstein-distance and coordinate-distribution terms."
        ),
    )
    parser.add_argument(
        "--no-trend-separation",
        dest="trend_separation",
        action="store_false",
        help="Disable the retained patch-distribution trend kernel.",
    )
    parser.set_defaults(trend_separation=True)
    if parser_only:
        return parser
