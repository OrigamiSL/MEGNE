"""The original D2 matching term on the production ordered encoder."""
import torch
from .common import JointGeometry, patch_pairs

PROFILE = dict(core_distance="D2=Theta/(N_query*N_key)",
               original_conditional_normalization_retained=True,
               information_families_mutually_exclusive=False)


class Kernel(JointGeometry):
    VARIANT = "only_d2"

    def forward(self, tokens, ages, valid, patches, query_index=None, diagnostics=False):
        r, norm, rq, nq = self.coordinates(tokens, ages, patches, query_index)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            theta = (2 * (patch_pairs(patches.sigma_inner, query_index)
                          - patch_pairs(patches.quantile_inner, query_index))).clamp_min(0.)
            distance = theta / (nq[..., None] * norm[..., None, :])
        return self.finish(distance, diagnostics, Theta=theta, norm=norm, r=r)
