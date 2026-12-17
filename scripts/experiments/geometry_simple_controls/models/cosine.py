"""Production ordered content with cosine temporal matching."""
from magne.ablations.distances.cosine import cosine_distance
from .common import ContentGeometry

PROFILE = dict(core_distance="content cosine dissimilarity",
               learned_content_projection_retained=True,
               conditional_statistics_age_matching=False)


class Kernel(ContentGeometry):
    VARIANT = "cosine"
    DISTANCE = staticmethod(cosine_distance)
