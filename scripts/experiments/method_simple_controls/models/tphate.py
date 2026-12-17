"""Reuse the tested T-PHATE diffusion-geometry history encoder."""
from magne.method_ablations.encoders.tphate import Encoder as NativeEncoder

PROFILE = dict(
    method="tphate", native_encoder="magne.method_ablations.encoders.tphate.Encoder",
    mechanism="Data affinity and temporal ACF diffusion-potential distance profile",
    native_FIT_input_StandardScaler=False,
    graph_scope="Only currently supplied causal history; no fitted test-trajectory graph",
    GDNN_geometry=False, quantile_branch=False, extra_statistics_feature=False,
    sensor_difference_feature=False, history_summary_branch=False,
)


class Encoder(NativeEncoder):
    """Unmodified native forward; original profile-to-feature readout retained."""
    pass
