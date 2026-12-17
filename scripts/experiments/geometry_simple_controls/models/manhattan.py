"""Production ordered content with Manhattan temporal matching."""
from magne.ablations.distances.manhattan import mean_manhattan
from .common import ContentGeometry

PROFILE = dict(core_distance="mean content Manhattan",
               learned_content_projection_retained=True,
               conditional_statistics_age_matching=False)


class Kernel(ContentGeometry):
    VARIANT = "manhattan"
    DISTANCE = staticmethod(mean_manhattan)
