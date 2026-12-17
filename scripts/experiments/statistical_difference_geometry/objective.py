"""Retained first-post local objective, explicitly bound to statistical J."""
from types import FunctionType

from scripts.experiments.J_sensor_differences.objective import EventLocalObjective as Original
from .model import statistical_differences


def _statistical_call():
    original = Original.__call__
    namespace = dict(original.__globals__)
    namespace['sensor_differences'] = statistical_differences
    return FunctionType(original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__)


call_statistical = _statistical_call()


class EventLocalObjective(Original):
    """Cache the first observed statistical difference for all three endpoints."""

    def __call__(self, model, batch, state_before, engine_ids, offset):
        loss, mask, audit = call_statistical(self, model, batch, state_before, engine_ids, offset)
        audit['auxiliary_updates'] = 'metadata J/A and first-post statistical compensation; D/background/old-r detached'
        audit['current_sensor_used'] = 'causal first-post moment/quantile differences; cached at later endpoints'
        audit['compensation_dimension'] = model.sensor_jump.in_features
        return loss, mask, audit
