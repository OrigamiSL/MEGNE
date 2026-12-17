"""Geometry-Driven Neural Network, preserving the validated backbone parameters."""
import torch

from magne.models.backbone import AbsoluteRUL
from magne.joint_observation.encoder import MaskAwarePatch
from .gdnn_geometry import QuantileStatistics
from .gdnn_attention import GDNNTimeAttention, GDNNCurrentPooling


class GDNN(AbsoluteRUL):
    def __init__(self, source, beta=.5):
        super().__init__(num_sensors=source.num_sensors,
            temporal_patch_size=source.temporal_patch_size,
            temporal_patch_stride=source.temporal_patch_stride,
            hidden_dim=source.embedding_dim, depth=len(source.blocks),
            num_heads=source.blocks[0].time_attention.num_heads,
            dropout=source.blocks[0].dropout.p, exposure_dim=source.exposure_dim,
            readout=source.readout, output_mode=source.output_mode,
            distribution_kernel=True)
        self.patch_embedding = MaskAwarePatch(self.patch_embedding)
        self.load_state_dict(source.state_dict(), strict=True)
        self.quantile_statistics = QuantileStatistics(self.temporal_patch_size, self.temporal_patch_stride)
        for block in self.blocks:
            block.time_attention = GDNNTimeAttention(block.time_attention, self.num_sensors, beta)
        self.current_pool = GDNNCurrentPooling(self.current_pool, self.num_sensors, beta)
        # This encoder is used exclusively with return_feature=True. Remove
        # its unused scalar predictor after assembling the validated backbone;
        # all active initial tensors and the constructor RNG schedule stay intact.
        for name in ('output_norm', 'residual_predictor', 'prior_bias',
                     'age_decay_raw', 'coverage_decay_raw', 'gate_exponent_raw'):
            delattr(self, name)

    def _patch_distribution(self, sequence, valid_cycle_mask):
        return self.quantile_statistics(sequence, valid_cycle_mask)


def install_gdnn(model, beta=.5):
    source = model.encoder.backbone
    device = next(source.parameters()).device
    # New module constructors must not change draws for nonattention modules or
    # subsequent minibatch schedules. Every retained parameter is copied exactly.
    with torch.random.fork_rng(devices=[]):
        model.encoder.backbone = GDNN(source, beta).to(device)
    return model
