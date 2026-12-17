"""Distance after a first-plus-second-order Volterra content-feature lift.

psi(c) = [c/sqrt(d), vec(c c^T)/d]. This is an explicit per-segment
second-order polynomial feature map, not a reproduction of the full VNN
architecture. Its pairwise squared distance includes fourth-order joint terms.
"""
from .euclidean import squared_euclidean


def volterra_distance(query, key):
    inner = query @ key.transpose(-1, -2)
    outer = (query.square().sum(-1)[..., None].square()
             + key.square().sum(-1)[..., None, :].square()
             - 2 * inner.square()).clamp_min(0.)
    return squared_euclidean(query, key) + outer / query.shape[-1] ** 2
