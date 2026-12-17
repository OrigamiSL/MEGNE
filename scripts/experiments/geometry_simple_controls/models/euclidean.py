"""Production ordered content with Euclidean temporal matching."""
from magne.ablations.distances.euclidean import squared_euclidean
from .common import ContentGeometry

PROFILE = dict(core_distance="mean squared content Euclidean",
               learned_content_projection_retained=True,
               conditional_statistics_age_matching=False)


class Kernel(ContentGeometry):
    VARIANT = "euclidean"
    DISTANCE = staticmethod(squared_euclidean)
