"""Squared Hilbert distance on explicit weighted distribution coordinates.

The caller controls the coordinates (raw quantiles, moments, or standardized
quantiles) and sensor averaging. There is no learned content or time branch.
"""


def squared_feature_distance(query, key):
    inner = query @ key.transpose(-1, -2)
    energy = query.square().sum(-1)[..., None] + key.square().sum(-1)[..., None, :]
    return (energy - 2 * inner).clamp_min(0.)
