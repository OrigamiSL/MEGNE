"""Fresh six-model controls on the accepted no-difference interfaces."""
from pathlib import Path
import copy
import torch
from magne.data.scaling import Scaler
from magne.joint_observation.factory import build_model
from magne.joint_observation.data import fit_observation
from magne.joint_observation.clocks import fit_observation_clock_units
from magne.observation_stability.obs_feature_age_bounded35_model import install as age35
from magne.observation_stability.no_wash_variance_model import install as noQ
from scripts.experiments.J_sensor_differences import common as accepted
from scripts.experiments.J_sensor_differences.no_wash_absolute import fit_absolute_observation
from scripts.experiments.geometry_simple_controls.wash_absolute import install as absolute_wash
from scripts.evaluation_v2.no_sensor_model import create_model as create_process_only, ProcessOnlyWashFilter
from .data import build_series, batch_chunk
from .models import METHODS, install_encoder, configure_input_units

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'results/model_controls'
VARIANTS = (*METHODS, 'no_gdnn')


def settings(method, fold=1, device='cuda:0'):
    if method not in VARIANTS:
        raise ValueError(method)
    args = accepted.settings('fresh_noQ', device)
    args.method_variant = method; args.use_sensor_differences = False
    args.seed = 2026; args.fold = int(fold)
    args.output = OUT/method/'seed_2026'/f'fold_{fold}'
    args.epochs = 20; args.patience = 1; args.minimum_mse_epochs = 5
    args.observation_warmup = 0 if method == 'no_gdnn' else 5
    args.aux_weight = 0. if method == 'no_gdnn' else 1.
    return args


def construct(relative, target_scale, method, install_seed, model_args,
              absolute_initialization=None):
    fresh = age35(build_model(relative, target_scale, device='cpu', **model_args))
    if method == 'no_gdnn':
        model = ProcessOnlyWashFilter(fresh)
        model.simple_sensor_interface = 'strict_metadata_water_process_only'
    else:
        if absolute_initialization is None:
            raise ValueError('Expected saved FIT-only absolute calibration')
        model = absolute_wash(noQ(fresh), absolute_initialization)
        model = install_encoder(model, method, install_seed)
    return model


def setup(frame, washes, split, args):
    active = frame[frame.physical_engine_id.isin(split['fit']+split['validation'])]
    if args.method_variant == 'no_gdnn':
        scaler = Scaler.fit(frame[frame.physical_engine_id.isin(split['fit'])])
        model, initialization = create_process_only(active, split['fit'], scaler, args)
        relative = fit_observation(active, split['fit'], scaler)
        original = copy.deepcopy(model.initialization_audit)
        model.simple_sensor_interface = 'strict_metadata_water_process_only'
        units = fit_observation_clock_units(active, split['fit'])
        encoder_audit = dict(encoder=False, Gaussian=False, sensor_inputs=False,
            known_margin_and_metadata_water_only=True, parameters=284)
    else:
        model, scaler, _, relative, original = accepted.setup(frame, washes, split, args)
        retained = {k: v.detach().clone() for k, v in model.state_dict().items()
            if k.startswith(('base.events.', 'base.initial_recovery.', 'memory.')) or k == 'base.install_variance_raw'}
        initialization = fit_absolute_observation(frame, split['fit'], scaler)
        model = absolute_wash(model, initialization)
        model = install_encoder(model, args.method_variant, args.seed+101)
        native_units = configure_input_units(frame, split['fit'], scaler, model)
        units = model.base.observation_clock_scale.detach().cpu().tolist()
        encoder_audit = copy.deepcopy(model.simple_method_audit)
        if any(not torch.equal(v, model.state_dict()[k]) for k, v in retained.items()):
            raise AssertionError('Native encoder replacement changed metadata wash/installation tensors')
    args.constructor_model_args = dict(modes=4, dropout=0., hidden_dim=32, depth=3,
        geometry_beta=args.geometry_beta, clock_units=units)
    no_sensor = args.method_variant == 'no_gdnn'
    audit = dict(method_variant=args.method_variant, from_scratch=True, no_weights_inherited=True,
        parameters=sum(p.numel() for p in model.parameters()), sensor_differences=False,
        sensor_J_input_dimension=0, sensor_reference_state=False,
        Gaussian_state_dimension=0 if no_sensor else 1,
        observation_condition_dimension=0 if no_sensor else 35,
        encoder_output_dimension=0 if no_sensor else 32,
        process_condition_dimension=1 if no_sensor else 11,
        raw_sensor_observation_dimension=0 if no_sensor else 10,
        wash_modes=4, event_outputs=5, independent_wash_variance=False,
        observation_warmup=args.observation_warmup, auxiliary_weight=args.aux_weight,
        simple_sensor_interface=model.simple_sensor_interface,
        absolute_observation_initialization=None if no_sensor else initialization,
        native_encoder_audit=encoder_audit, original_initialization_audit=original,
        native_encoder_time_coordinate='actual elapsed physical days',
        raw_Gaussian_sensor_coordinate='existing TRAIN median/IQR causal repair' if not no_sensor else None,
        native_input_normalization=None if no_sensor else native_units,
        constructor_model_args=args.constructor_model_args)
    model.method_control_audit = copy.deepcopy(audit)
    return model, scaler, initialization, relative, audit


def series_for(method, frame, washes, scaler, device):
    return build_series(frame, washes, scaler, device, method)
