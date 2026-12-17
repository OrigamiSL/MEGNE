"""Independent memory-order experiments around the retained MAGNE estimator."""

from .model import GatedCascade, create_model, describe_order

__all__ = ["GatedCascade", "create_model", "describe_order"]
