"""Production ordered content with the existing second-order feature distance."""
from magne.ablations.distances.volterra import volterra_distance
from .common import ContentGeometry

PROFILE = dict(core_distance="first-plus-second-order Volterra feature distance",
               learned_content_projection_retained=True,
               conditional_statistics_age_matching=False,
               full_VNN_architecture_reproduced=False)


class Kernel(ContentGeometry):
    VARIANT = "volterra2"
    DISTANCE = staticmethod(volterra_distance)
