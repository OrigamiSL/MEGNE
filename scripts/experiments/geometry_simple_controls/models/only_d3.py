"""The original D3 matching term; surplus distribution fields are ignored."""
import torch
from .common import JointGeometry, patch_pairs

PROFILE = dict(core_distance="D3=S*C",
               original_conditional_scale_and_representation_retained=True,
               information_families_mutually_exclusive=False)


class Kernel(JointGeometry):
    VARIANT = "only_d3"

    def forward(self, tokens, ages, valid, patches, query_index=None, diagnostics=False):
        r, norm, rq, nq = self.coordinates(tokens, ages, patches, query_index)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            matching = rq @ r.transpose(-1, -2)
            conditional = (2 - 2 * (1 + matching)
                           / (nq[..., None] * norm[..., None, :])).clamp_min(0.)
            scale = patch_pairs(patches.sigma_inner, query_index)
            distance = scale * conditional
        return self.finish(distance, diagnostics, conditional_C=conditional,
                           S=scale, norm=norm, r=r, matching=matching)
