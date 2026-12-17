"""One observed initial margin per physical engine, never per window/wash/install."""
import pandas as pd

from .access import TARGET


def attach_initial_reference(frame):
    result = frame.copy()
    first = result.sort_values(["physical_engine_id", "observation_datetime", "installation_id"]).groupby("physical_engine_id", sort=False).head(1)
    lookup = first.set_index("physical_engine_id")
    result["initial_egthdm_c"] = result.physical_engine_id.map(lookup[TARGET])
    result["initial_observation_datetime"] = pd.to_datetime(result.physical_engine_id.map(lookup.observation_datetime))
    result["initial_installation_id"] = result.physical_engine_id.map(lookup.installation_id)
    result["is_initial_reference"] = ((result.observation_datetime == result.initial_observation_datetime) & (result.installation_id == result.initial_installation_id)).astype(int)
    result["days_since_initial_observation"] = (result.observation_datetime - result.initial_observation_datetime).dt.total_seconds() / 86400.
    if int(result.is_initial_reference.sum()) != result.physical_engine_id.nunique():
        raise AssertionError("Expected exactly one initial margin per engine")
    return result
