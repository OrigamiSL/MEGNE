"""VNN control with no raw sensor-difference waterwash or Gaussian path.

The production ordered encoder supplies normalized latent content to the
first/second-order Volterra geometry.
The absolute ten-sensor likelihood and background process remain; the Gaussian
state has one health coordinate.  No raw first-sensor reference-error state,
sensor-difference J head, or long-term summary exists in this control.
"""
from __future__ import annotations

from scripts.experiments.geometry_simple_controls import common as source
from scripts.experiments.geometry_simple_controls.data import batch_chunk

VARIANT='volterra2'
CANONICAL_VARIANT='volterra2_absolute_sensor_no_difference'
PROFILE=dict(
    family=CANONICAL_VARIANT,
    sensor_difference_J=False, raw_difference_Gaussian=False,
    Gaussian_state_dimension=1, raw_reference_error_states=False,
    absolute_current_sensor_likelihood=True, absolute_previous_sensor_process=True,
    production_ordered_encoder_and_normalized_latent_Volterra_features=True,
    statistics_and_age_conditioned_matching=False, quantile_kernel=False,
    metadata_wash_and_memory_retained=True, independent_wash_variance=False,
)


def settings(variant=VARIANT, fold=1, device='cuda:0'):
    if variant!=VARIANT: raise ValueError(variant)
    args=source.settings(VARIANT, fold, device)
    args.use_sensor_differences=False
    return args


def construct(relative, target_scale, variant=VARIANT, install_seed=2127, model_args=None,
              absolute_initialization=None):
    if variant!=VARIANT: raise ValueError(variant)
    model=source.construct(relative, target_scale, VARIANT, install_seed, model_args,
                           absolute_initialization=absolute_initialization)
    audit_model(model)
    return model


def setup(frame, washes, split, args):
    args.geometry_variant=VARIANT; args.variant='fresh_noQ'; args.use_sensor_differences=False
    model, scaler, initialization, relative, audit=source.setup(frame, washes, split, args)
    audit_model(model)
    audit.update(PROFILE)
    return model, scaler, initialization, relative, audit


def series_for(variant, frame, washes, scaler, device):
    if variant!=VARIANT: raise ValueError(variant)
    return source.series_for(VARIANT, frame, washes, scaler, device)


def audit_model(model):
    if getattr(model, 'use_sensor_compensation', None) is not False or hasattr(model, 'sensor_jump'):
        raise AssertionError('VNN retained a forbidden raw sensor-difference J route')
    if hasattr(model.base, 'history') or hasattr(model.base, 'observation_context'):
        raise AssertionError('VNN retained a removed historical summary/context')
    if model.simple_sensor_interface!='p0_absolute10_with_retained_metadata_wash':
        raise AssertionError('VNN is not using the declared absolute, no-reference likelihood')
    if model.base.control[0].in_features!=11 or model.base.offset.in_features!=35:
        raise AssertionError('Unexpected VNN absolute sensor/process widths')
    if model.base.events[-1].out_features!=5:
        raise AssertionError('Metadata wash writer must remain variance-free')
    model.final_validation_information_audit=dict(PROFILE)
    return dict(PROFILE)
