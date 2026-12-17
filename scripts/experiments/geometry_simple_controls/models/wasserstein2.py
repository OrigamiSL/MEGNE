"""Unconditioned empirical W2 score with raw quantile Values."""
from .common import KernelBase, patch_pairs

PROFILE = dict(core_distance="mean empirical univariate squared Wasserstein",
               learned_temporal_matching=False, quantile_kernel=True,
               conditional_statistics_age_matching=False)


class Kernel(KernelBase):
    VARIANT = "wasserstein2"

    def forward(self, tokens, ages, valid, patches, query_index=None, diagnostics=False):
        moment = patch_pairs(patches.moment_distance, query_index)
        shape = (2 * (patch_pairs(patches.sigma_inner, query_index)
                      - patch_pairs(patches.quantile_inner, query_index))).clamp_min(0.)
        distance = (moment + shape).expand(-1, tokens.shape[1], self.heads, -1, -1)
        return self.finish(distance, diagnostics, moment=moment, shape=shape)
