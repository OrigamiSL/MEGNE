"""Original twelve-sensor cache with signed manual-reference time and no guard."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
from sage import support
from sage.cli import main as legacy_parser
from sage.constants import ELIGIBLE
from sage.data import build_windows, relative_decay_initialization, sobolev_scales
from magne.data.dataset import load_observations

TIME_KEYS = ["physical_engine_id","installation_id","observation_datetime"]
CURRENT_KEYS = [*TIME_KEYS,"observation_index"]


def configuration(device="cpu"):
    args=legacy_parser(parser_only=True).parse_args([
        "--csv",str(ROOT/'data/case/original.csv.gz'),"--extra-sensors","DEGT","GPCN25",
        "--no-bounded-relative-decay-gate","--anchored-reference-rate-head",
        "--device",str(device)])
    support.SENSORS=list(support.DEFAULT_SENSORS)+list(args.extra_sensors)
    return args


def fit_units(frame,engines):
    train=frame[frame.physical_engine_id.isin(engines)]
    if train.empty:
        raise ValueError("No TRAIN records for signed-reference units")
    sensor=support.RobustScaler.fit(train,support.TARGET)
    clock=support.ClockScaler.fit(train,use_wash_context=True,use_reference_clock=True)
    return sensor,clock


def windows(frame,engines,sensor,clock,window=200):
    arrays=build_windows(frame,engines,sensor,clock,window)
    metadata=arrays[6]
    if len(metadata)!=int((frame[ELIGIBLE]&frame.physical_engine_id.isin(engines)).sum()):
        raise AssertionError("A zero-guard endpoint was omitted")
    return arrays


def scored_metadata(metadata,frame):
    """Exclude only MAGNE's supplied original m0 from paired evaluation."""
    extra=frame[["segment_id","physical_engine_id","observation_index","is_initial_reference",
        "installation_id","current_installation_observation_index","wash_post_egtm_datetime",
        "audit_interval_start_datetime","legacy_target_egthdm_c","event_observation_rank"]]
    result=metadata.merge(extra,on=["segment_id","physical_engine_id","observation_index"],
                          how="left",validate="one_to_one")
    if result.current_installation_observation_index.isna().any():
        raise AssertionError("A scored endpoint lacks a current installation identity")
    result=result.rename(columns={"observation_index":"legacy_segment_observation_index"})
    result["observation_index"]=result.current_installation_observation_index.astype(int)
    return result
