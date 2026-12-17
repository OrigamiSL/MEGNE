"""Reuse the tested TimeMixer history encoder and its native restoration."""
from magne.method_ablations.encoders.timemixer import Encoder as NativeEncoder

PROFILE = dict(
    method="timemixer", native_encoder="magne.method_ablations.encoders.timemixer.Encoder",
    mechanism="Three-scale seasonal/trend PDM and sensor-domain FMM readout",
    native_FIT_input_StandardScaler=True,
    mean_and_std_use="Native per-scale Normalize and ten-sensor-domain restoration",
    GDNN_geometry=False, quantile_branch=False, extra_statistics_feature=False,
    sensor_difference_feature=False, history_summary_branch=False,
)


class Encoder(NativeEncoder):
    """Unmodified native forward; no parallel scale feature is appended."""
    pass
