"""TRAIN-only, timestamp-defined local event supervision plans.

Indices are zero based in the complete physical-engine stream, including its
original known first observation, in the same order as production build_series.
The plan never changes a production tensor or excludes a main-loss endpoint.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd


def _engine_frame(frame: pd.DataFrame, engine: str) -> pd.DataFrame:
    return frame.loc[frame.physical_engine_id.astype(str) == engine].sort_values(
        ["observation_datetime", "installation_id"]).reset_index(drop=True)


def fit_gap_cutoff(frame: pd.DataFrame, train_engines) -> dict[str, Any]:
    """Fit the pooled positive, same-install adjacent-gap Q95 on TRAIN only."""
    engines = sorted(set(map(str, train_engines)))
    selected = frame.loc[frame.physical_engine_id.astype(str).isin(engines)].sort_values(
        ["physical_engine_id", "installation_id", "observation_datetime"])
    if set(selected.physical_engine_id.astype(str)) != set(engines):
        raise ValueError("Every declared TRAIN engine must have observations")
    gaps = selected.groupby(["physical_engine_id", "installation_id"]).observation_datetime.diff()
    days = gaps.dt.total_seconds().to_numpy(dtype=np.float64)/86400.
    days = days[np.isfinite(days) & (days > 0)]
    if not len(days):
        raise ValueError("TRAIN has no positive same-install adjacent intervals")
    quantiles = np.quantile(days, [.5, .9, .95], method="linear")
    return dict(train_engines=engines, positive_same_install_intervals=len(days),
        median_days=float(quantiles[0]), Q90_days=float(quantiles[1]),
        Q95_days=float(quantiles[2]), quantile_method="linear", threshold_quantile=.95)


def build_event_plan(frame: pd.DataFrame, washes: pd.DataFrame, train_engines,
                     scaler, *, chunk_size: int | None = None) -> dict[str, Any]:
    """Build up to three actual post-event targets, including the wash date.

    Only TRAIN engines receive supervised windows. Selection uses fit engines;
    outer-train refitting must call this again with the outer-train engine set.
    ``pre_target`` is a supervised-loss label, never an inference input.
    """
    required = {"physical_engine_id", "installation_id", "observation_datetime",
                "observation_index", "target_egthdm_c", "is_initial_reference"}
    if required-set(frame):
        raise ValueError("Missing observation columns: "+str(sorted(required-set(frame))))
    if not pd.api.types.is_datetime64_any_dtype(frame.observation_datetime):
        raise TypeError("Observation timestamps must already be parsed")
    if not pd.api.types.is_datetime64_any_dtype(washes.wash_datetime):
        raise TypeError("Wash timestamps must already be parsed")
    if washes.duplicated(["physical_engine_id", "wash_datetime"]).any():
        raise ValueError("Duplicated wash keys would make the original ordinal ambiguous")
    if frame.duplicated(["physical_engine_id", "installation_id", "observation_datetime",
                         "observation_index"]).any():
        raise ValueError("Observation keys must be unique")
    if chunk_size is not None and chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    units = fit_gap_cutoff(frame, train_engines)
    cutoff = units["Q95_days"]
    center, scale = float(scaler.target_center), float(scaler.target_scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The existing TRAIN target scale must be positive")
    by_engine, counts, reasons, stops = {}, {}, Counter(), Counter()
    seen, cross_chunk = 0, 0
    for engine in units["train_engines"]:
        rows = _engine_frame(frame, engine)
        times = rows.observation_datetime.to_numpy(dtype="datetime64[ns]")
        days = ((times-times[0])/np.timedelta64(1, "D")).astype(np.float64)
        known = rows.is_initial_reference.to_numpy(dtype=bool)
        installs = rows.installation_id.astype(str).to_numpy()
        # Match the production history target calculation, including float32
        # casting before subtraction/division by the saved TRAIN constants.
        labels = (rows.target_egthdm_c.to_numpy(dtype=np.float32)-center)/scale
        events = washes.loc[washes.physical_engine_id.astype(str) == engine].sort_values(
            "wash_datetime").reset_index(drop=True)
        event_times = events.wash_datetime.to_numpy(dtype="datetime64[ns]")
        event_days = ((event_times-times[0])/np.timedelta64(1, "D")).astype(np.float64)
        engine_windows = []
        for event_index, event in enumerate(events.itertuples(index=False)):
            tau = event_times[event_index]
            if tau < times[0] or tau > times[-1]:
                continue
            seen += 1
            first_post = int(np.searchsorted(times, tau, side="left"))
            pre = first_post-1
            if pre < 0 or first_post >= len(rows):
                reasons["no_strict_pre_or_post_observation"] += 1
                continue
            next_tau = event_times[event_index+1] if event_index+1 < len(events) else None
            if next_tau is not None and times[first_post] >= next_tau:
                reasons["next_wash_before_first_observation"] += 1
                continue
            # Count all logged events in the actual observation gap, including
            # older writes without an intervening measurement.
            n_gap = int(np.searchsorted(event_times, times[first_post], side="right")
                        - np.searchsorted(event_times, times[pre], side="right"))
            if n_gap != 1:
                reasons["multiple_washes_in_pre_first_post_gap"] += 1
                continue
            install = str(event.installation_id) if hasattr(event, "installation_id") else installs[first_post]
            if installs[pre] != install or installs[first_post] != install:
                reasons["pre_or_first_post_crosses_installation"] += 1
                continue
            pre_lag = float(event_days[event_index]-days[pre])
            if pre_lag > cutoff:
                reasons["pre_lag_above_TRAIN_Q95"] += 1
                continue
            posts, stop = [], "series_end"
            for index in range(first_post, len(rows)):
                if next_tau is not None and times[index] >= next_tau:
                    stop = "next_wash"
                    break
                if installs[index] != install:
                    stop = "installation_change"
                    break
                if known[index]:
                    stop = "known_margin_reset"
                    break
                posts.append(index)
                if len(posts) == 3:
                    stop = "three_point_limit"
                    break
            if not posts:
                reasons["no_post_before_stop"] += 1
                stops[stop] += 1
                continue
            if not np.isfinite(labels[pre]):
                raise ValueError("A supervised pre-event target is nonfinite")
            context = np.asarray([np.log1p(max(float(event_days[event_index]), 0.)),
                                  np.log1p(event_index+1)], dtype=np.float32)
            window = dict(event_id=f"{engine}|{install}|{pd.Timestamp(tau).isoformat()}",
                physical_engine_id=engine, installation_id=install,
                wash_datetime=pd.Timestamp(tau).isoformat(),
                event_index=event_index, global_wash_ordinal=event_index+1,
                event_slot=0, pre_index=pre, first_post_index=first_post,
                post_indices=posts, pre_time_days=float(days[pre]),
                event_time_days=float(event_days[event_index]),
                post_time_days=[float(days[index]) for index in posts],
                post_elapsed_days=[float(days[index]-days[pre]) for index in posts],
                post_age_days=[float(days[index]-event_days[event_index]) for index in posts],
                pre_target=float(labels[pre]), expected_context=context.astype(float).tolist(),
                pre_lag_days=pre_lag, TRAIN_gap_Q95_days=cutoff, stop_reason=stop,
                first_post_same_calendar_day=bool(pd.Timestamp(times[first_post]).normalize()
                                                 == pd.Timestamp(tau).normalize()))
            engine_windows.append(window)
            reasons["eligible"] += 1
            stops[stop] += 1
            if chunk_size is not None and pre//chunk_size != posts[-1]//chunk_size:
                cross_chunk += 1
        by_engine[engine] = engine_windows
        counts[engine] = sum(len(window["post_indices"]) for window in engine_windows)
    windows = [window for values in by_engine.values() for window in values]
    first_ages = np.asarray([w["post_age_days"][0] for w in windows], dtype=float)
    last_ages = np.asarray([w["post_age_days"][-1] for w in windows], dtype=float)
    def duration_audit(values):
        if not len(values):
            return dict(n=0)
        return dict(n=len(values), Q50_days=float(np.quantile(values, .5)),
            Q95_days=float(np.quantile(values, .95)), max_days=float(values.max()),
            above3days=int((values > 3).sum()), above10days=int((values > 10).sum()),
            above30days=int((values > 30).sum()))
    report = dict(schema_version="event_local_response_plan_v1", TRAIN_gap_units=units,
        eligible_physical_engines=sum(bool(values) for values in by_engine.values()),
        TRAIN_physical_engines=len(by_engine), observed_span_events_seen=seen,
        event_eligibility_counts=dict(reasons), stop_counts=dict(stops),
        eligible_events=len(windows), eligible_points=sum(counts.values()),
        post_window_lengths=dict(Counter(len(w["post_indices"]) for w in windows)),
        same_calendar_day_first_posts=sum(w["first_post_same_calendar_day"] for w in windows),
        chunk_size=chunk_size, windows_crossing_chunk_boundary=cross_chunk if chunk_size is not None else None,
        first_post_elapsed_audit=duration_audit(first_ages),
        last_planned_post_elapsed_audit=duration_audit(last_ages),
        uses_targets_for_eligibility=False, supervised_label_field="pre_target only",
        main_loss_rows_removed=0, first_post_policy="first actual observation, including same calendar day",
        inference_inputs_changed=False)
    return dict(events_by_engine=by_engine, eligible_counts=counts, report=report)


def attach_event_plan(series: dict, plan: dict) -> dict:
    """Attach supervision attributes; leave every original values tensor intact."""
    for engine, item in series.items():
        item.aux_event_windows = plan["events_by_engine"].get(str(engine), [])
        item.aux_eligible_points = plan["eligible_counts"].get(str(engine), 0)
    return series
