"""Load extracted observations and attach the single physical-engine reference."""
import pandas as pd
from .initial import attach_initial_reference


def load_observations(path):
    frame = pd.read_csv(path, dtype={"physical_engine_id": str}, parse_dates=["observation_datetime", "wash_datetime"])
    frame = frame.sort_values(["physical_engine_id", "installation_id", "observation_datetime"]).reset_index(drop=True)
    return attach_initial_reference(frame)
