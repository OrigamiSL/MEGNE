"""Unit-scale normalized conditional-content geometry with no statistics."""


def normalized_content_distance(query, key):
    inner = query @ key.transpose(-1, -2)
    nq = (1 + query.square().sum(-1)).sqrt()[..., None]
    nk = (1 + key.square().sum(-1)).sqrt()[..., None, :]
    return (2 * (1 - (1 + inner) / (nq * nk))).clamp_min(0.)
