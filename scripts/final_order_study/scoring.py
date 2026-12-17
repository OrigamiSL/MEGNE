"""Additional order-study scoring; never excludes main-loss or test rows."""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from magne.joint_observation.training import metrics as original_metrics

ROOT = Path(__file__).resolve().parents[2]
LEGACY_KIND = "legacy_post_reference_interval"
EVENT_KEYS = ["physical_engine_id", "installation_id", "wash_datetime"]


def validate_window(value):
    if not isinstance(value, dict) or not value.get("basis"):
        raise ValueError("The campaign must identify the DATA-defined postwash period or explicit user fallback")
    kind = value.get("kind", "fixed_days")
    if kind == LEGACY_KIND:
        if value.get("upper_inclusive", False):
            raise ValueError("The original Post-reference exclusion interval is upper-open")
        if value.get("start_field", value.get("start", "wash_datetime")) != "wash_datetime" or value.get("end_field", value.get("end", "post_datetime")) != "post_datetime":
            raise ValueError("The DATA interval must use WW_DATE to Post_EGTM_DATE1")
        digest = str(value["source_sha256"])
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("The Post-reference CSV requires its exact SHA256")
        result = dict(kind=kind, basis=str(value["basis"]), source_csv=str(value["source_csv"]),
            source_sha256=digest, start="wash_datetime", end="post_datetime", upper_inclusive=False)
        if value.get("source_day_field"):
            result["source_day_field"] = str(value["source_day_field"])
        if value.get("source_events") is not None:
            result["source_events"] = int(value["source_events"])
        return result
    if kind != "fixed_days":
        raise ValueError("Unknown postwash scoring interval kind")
    days = float(value["days"])
    if not np.isfinite(days) or days <= 0:
        raise ValueError("Postwash scoring days must be positive and finite")
    return dict(kind="fixed_days", days=days, basis=str(value["basis"]),
                upper_inclusive=bool(value.get("upper_inclusive", False)))


def study_window(campaign):
    """Real experiments cannot silently use a provisional/fallback interval."""
    if campaign.get("scoring_ready") is not True:
        raise ValueError("The DATA postwash scoring definition is not ready")
    window = validate_window(campaign["postwash_window"])
    if window["kind"] != LEGACY_KIND:
        raise ValueError("Real order study requires the original event-specific Post-reference intervals")
    return window


def window_source_path(window):
    window = validate_window(window)
    if window["kind"] != LEGACY_KIND:
        return None
    path = Path(window["source_csv"])
    return path.resolve() if path.is_absolute() else (ROOT/path).resolve()


def legacy_intervals(washes, window):
    """One Post date for every locked-manifest event; never invent a cutoff."""
    window = validate_window(window)
    if window["kind"] != LEGACY_KIND:
        raise ValueError("Expected event-specific DATA intervals")
    path = window_source_path(window)
    if hashlib.sha256(path.read_bytes()).hexdigest() != window["source_sha256"]:
        raise ValueError("Postwash DATA coverage error: source SHA256 changed")
    day_field = window.get("source_day_field")
    required = EVENT_KEYS+["post_datetime"]+([day_field] if day_field else [])
    reports = pd.read_csv(path, usecols=required,
        dtype={"physical_engine_id":str,"installation_id":str})
    reports["wash_datetime"] = pd.to_datetime(reports.wash_datetime, errors="raise")
    reports["post_datetime"] = pd.to_datetime(reports.post_datetime, errors="raise")
    events = washes[EVENT_KEYS].copy()
    for name in ("physical_engine_id", "installation_id"):
        if events[name].isna().any() or reports[name].isna().any():
            raise ValueError("Postwash DATA coverage error: missing event identity")
        events[name] = events[name].astype(str)
    events["wash_datetime"] = pd.to_datetime(events.wash_datetime, errors="raise")
    if window.get("source_events") is not None and len(events) != window["source_events"]:
        raise ValueError("Postwash DATA coverage error: manifest event count differs")
    if events.duplicated(EVENT_KEYS).any() or reports.duplicated(EVENT_KEYS).any():
        raise ValueError("Postwash DATA coverage error: duplicated event key")
    result = events.merge(reports, on=EVENT_KEYS, how="left", validate="one_to_one", indicator=True)
    missing = ~result._merge.eq("both") | result.post_datetime.isna()
    if missing.any():
        raise ValueError(f"Postwash DATA coverage error: {int(missing.sum())} manifest events lack a Post date")
    if not (result.post_datetime > result.wash_datetime).all():
        raise ValueError("Postwash DATA coverage error: invalid interval ordering")
    result = result.drop(columns="_merge")
    delay = (result.post_datetime-result.wash_datetime).dt.total_seconds()/86400.
    if day_field:
        raw_days = pd.to_numeric(result[day_field], errors="raise")
        if not np.isfinite(raw_days).all() or not delay.eq(raw_days).all():
            raise ValueError("Postwash DATA coverage error: raw day field and Post date disagree")
    result.attrs["audit"] = dict(events=len(result), source_csv=str(path),
        source_sha256=window["source_sha256"], no_missing_Post_dates=True,
        raw_day_field=day_field, raw_day_field_matches_dates=bool(day_field),
        delay_days_counts={str(k):int(v) for k,v in delay.value_counts().sort_index().items()})
    return result


def wash_window_mask(prediction, washes, window):
    """Union of the campaign's recorded-postwash DATA scoring intervals.

    The interval is an additional metric, never a model protection or row
    exclusion. Date precision does not establish within-day physical ordering.
    """
    window = validate_window(window)
    mask = np.zeros(len(prediction), dtype=bool)
    if window["kind"] == LEGACY_KIND:
        intervals = legacy_intervals(washes, window)
        # Match legacy asof semantics: select the latest recorded event first,
        # then check its Post-reference end, within the same installation.
        for (engine, install), positions in prediction.groupby(
                ["physical_engine_id", "installation_id"], sort=False).indices.items():
            positions = np.asarray(positions)
            dates = prediction.iloc[positions].observation_datetime.to_numpy(dtype="datetime64[ns]")
            events = intervals[(intervals.physical_engine_id == str(engine)) &
                               (intervals.installation_id == str(install))].sort_values("wash_datetime")
            starts = events.wash_datetime.to_numpy(dtype="datetime64[ns]")
            ends = events.post_datetime.to_numpy(dtype="datetime64[ns]")
            if not len(starts):
                continue
            index = np.searchsorted(starts, dates, side="right")-1
            valid = index >= 0
            eligible = np.zeros(len(dates), dtype=bool)
            eligible[valid] = dates[valid] < ends[index[valid]]
            mask[positions] = eligible
        return mask
    for engine, positions in prediction.groupby("physical_engine_id", sort=False).indices.items():
        positions = np.asarray(positions)
        dates = prediction.iloc[positions].observation_datetime.to_numpy(dtype="datetime64[ns]")
        events = washes.loc[washes.physical_engine_id.astype(str) == str(engine), "wash_datetime"]
        events = np.sort(events.to_numpy(dtype="datetime64[ns]"))
        if not len(events):
            continue
        index = np.searchsorted(events, dates, side="right")-1
        valid = index >= 0
        lag = np.full(len(dates), np.inf)
        lag[valid] = (dates[valid]-events[index[valid]])/np.timedelta64(1, "D")
        upper = lag <= window["days"] if window["upper_inclusive"] else lag < window["days"]
        mask[positions] = valid & (lag >= 0.) & upper
    return mask


def subset_metrics(prediction):
    if not len(prediction):
        return dict(rows=0, engines=0, mae_c=None, engine_macro_mae_c=None)
    error = (prediction.prediction_egthdm_c-prediction.target_egthdm_c).abs()
    work = pd.DataFrame({"engine": prediction.physical_engine_id.to_numpy(),
                         "error": error.to_numpy()})
    return dict(rows=len(prediction), engines=int(work.engine.nunique()),
                mae_c=float(error.mean()),
                engine_macro_mae_c=float(work.groupby("engine").error.mean().mean()))


def metrics(prediction, washes, window):
    window = validate_window(window)
    result = original_metrics(prediction)
    result["postwash_data_window"] = dict(subset_metrics(prediction[wash_window_mask(prediction, washes, window)]),
        interval="[wash_datetime,post_datetime)" if window["kind"] == LEGACY_KIND else
            "[0,days]" if window["upper_inclusive"] else "[0,days)", window_definition=window,
        main_or_training_rows_removed=0,
        interpretation="date-log scoring window only; not an exclusion or known exact postwash time")
    return result
