"""Reuse the tested Non-stationary Transformer history encoder."""
from magne.method_ablations.encoders.nonstationary import Encoder as NativeEncoder

PROFILE = dict(
    method="nonstationary", native_encoder="magne.method_ablations.encoders.nonstationary.Encoder",
    mechanism="Instance stationarization and tau/delta de-stationary attention",
    native_FIT_input_StandardScaler=True,
    mean_and_std_use="Original stationarization and tau/delta projectors only",
    GDNN_geometry=False, quantile_branch=False, extra_statistics_feature=False,
    sensor_difference_feature=False, history_summary_branch=False,
)


class Encoder(NativeEncoder):
    """Unmodified native forward; output is the existing 32D feature readout."""
    pass
