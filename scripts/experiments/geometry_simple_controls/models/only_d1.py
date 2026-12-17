"""Fixed raw mean/scale score and raw mean/scale Values."""
from .common import KernelBase, patch_pairs

PROFILE = dict(core_distance="D1=original moment distance",
               learned_temporal_matching=False, quantile_kernel=False,
               conditional_statistics_age_matching=False)


class Kernel(KernelBase):
    VARIANT = "only_d1"

    def forward(self, tokens, ages, valid, patches, query_index=None, diagnostics=False):
        distance = patch_pairs(patches.moment_distance, query_index).expand(
            -1, tokens.shape[1], self.heads, -1, -1)
        return self.finish(distance, diagnostics, moment=distance)
