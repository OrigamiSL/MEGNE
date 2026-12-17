"""Reuse the tested irregular-time CfC history encoder."""
from magne.method_ablations.encoders.cfc import Encoder as NativeEncoder

PROFILE = dict(
    method="cfc", native_encoder="magne.method_ablations.encoders.cfc.Encoder",
    mechanism="CfC nonlinear state interpolation using actual elapsed days",
    native_FIT_input_StandardScaler=False,
    native_clock_rule="Chronological physical elapsed days, not normalized installation age",
    GDNN_geometry=False, quantile_branch=False, extra_statistics_feature=False,
    sensor_difference_feature=False, history_summary_branch=False,
)


class Encoder(NativeEncoder):
    """Unmodified native forward; the caller supplies the actual day clock."""
    pass
