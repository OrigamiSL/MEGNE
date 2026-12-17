import numpy as np
import pandas as pd

from ..data.access import TARGET


def regression_metrics(frame):
    if not len(frame):
        return {"rows": 0, "engines": 0, "rmse_c": None, "mae_c": None, "engine_macro_rmse_c": None, "engine_macro_mae_c": None}
    errors = frame.prediction_egthdm_c.to_numpy() - frame[TARGET].to_numpy()
    working = frame[["physical_engine_id"]].copy()
    working["se"] = errors ** 2
    working["ae"] = np.abs(errors)
    engine = working.groupby("physical_engine_id").agg(mse=("se", "mean"), mae=("ae", "mean"))
    return {"rows": len(frame), "engines": len(engine), "rmse_c": float(np.sqrt(np.mean(errors ** 2))), "mae_c": float(np.mean(np.abs(errors))), "engine_macro_rmse_c": float(np.sqrt(engine.mse).mean()), "engine_macro_mae_c": float(engine.mae.mean())}


def event_changes(frame):
    result = []
    for installation, group in frame.groupby("installation_id", sort=True):
        intervals = {int(count): g.sort_values("observation_datetime") for count, g in group.groupby("prior_wash_count")}
        for count, before in intervals.items():
            after = intervals.get(count + 1)
            if after is None or len(before) < 5 or len(after) < 5:
                continue
            before, after = before.tail(5), after.head(5)
            true_change = float(after[TARGET].mean() - before[TARGET].mean())
            pred_change = float(after.prediction_egthdm_c.mean() - before.prediction_egthdm_c.mean())
            result.append({"installation_id": installation, "physical_engine_id": str(group.physical_engine_id.iloc[0]), "wash_number": count + 1, "gap_days": float((after.observation_datetime.min() - before.observation_datetime.max()).total_seconds() / 86400.), "true_change_c": true_change, "predicted_change_c": pred_change, "error_c": pred_change - true_change})
    return pd.DataFrame(result)


def all_metrics(frame):
    has = frame.has_wash.astype(bool)
    days = frame.days_since_wash
    masks = {
        "all": np.ones(len(frame), dtype=bool), "before_first_wash": ~has,
        "postwash_0_3d": has & (days < 3), "postwash_3_10d": has & (days >= 3) & (days < 10),
        "postwash_10_30d": has & (days >= 10) & (days < 30), "postwash_ge30d": has & (days >= 30),
        "excluding_same_day": frame.same_day_as_wash == 0,
        "history_le20": frame.effective_history <= 20,
    }
    result = {name: regression_metrics(frame[mask]) for name, mask in masks.items()}
    events = event_changes(frame)
    result["wash_change"] = {"definition": "difference of mean margins in last/first five observations, observational association not causal effect", "events": len(events)}
    if len(events):
        result["wash_change"].update(rmse_c=float(np.sqrt(np.mean(events.error_c ** 2))), mae_c=float(events.error_c.abs().mean()))
        near = events[events.gap_days <= 7]
        result["wash_change_within_7d"] = {"events": len(near), "rmse_c": float(np.sqrt(np.mean(near.error_c ** 2))) if len(near) else None, "mae_c": float(near.error_c.abs().mean()) if len(near) else None}
    return result
