"""Mean squared Euclidean distance on the supplied coordinates."""


def squared_euclidean(query, key):
    inner = query @ key.transpose(-1, -2)
    energy = query.square().sum(-1)[..., None] + key.square().sum(-1)[..., None, :]
    return (energy - 2 * inner).clamp_min(0.) / query.shape[-1]
