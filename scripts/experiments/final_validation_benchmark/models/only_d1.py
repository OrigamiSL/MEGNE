"""Moment-only D1: all sensor paths use means and population stds only."""
from .moment_only import (
    CANONICAL_VARIANT, Kernel, PROFILE, batch_chunk, construct,
    fit_moment_observation, prepare_batch, series_for, settings, setup,
)

VARIANT='only_d1'
