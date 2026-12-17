"""Reuse the tested Sparse Mixture of Learned Kernels history encoder."""
from magne.method_ablations.encoders.smolk import Encoder as NativeEncoder

PROFILE = dict(
    method="smolk", native_encoder="magne.method_ablations.encoders.smolk.Encoder",
    mechanism="Instance-standardized multi-receptive-field learned kernels",
    native_FIT_input_StandardScaler=False,
    mean_and_std_use="Native waveform standardization only",
    GDNN_geometry=False, quantile_branch=False, extra_statistics_feature=False,
    sensor_difference_feature=False, history_summary_branch=False,
)


class Encoder(NativeEncoder):
    """Unmodified native forward; retains the original additive feature head."""
    pass
