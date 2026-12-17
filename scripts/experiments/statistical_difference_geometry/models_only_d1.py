"""Independent location-scale/statistical-difference model entry."""
from .model import get_spec

VARIANT = 'only_d1'


def specification():
    return get_spec(VARIANT)


def construct(saved, device='cpu'):
    return specification().construct(saved, device)
