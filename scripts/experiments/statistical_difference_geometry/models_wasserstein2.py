"""Independent empirical-W2/statistical-difference model entry."""
from .model import get_spec

VARIANT = 'wasserstein2'


def specification():
    return get_spec(VARIANT)


def construct(saved, device='cpu'):
    return specification().construct(saved, device)
