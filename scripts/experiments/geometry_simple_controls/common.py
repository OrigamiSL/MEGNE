"""Fresh models following the explicit W2/D1 versus no-difference contract."""
from pathlib import Path
import copy
import torch
from magne.joint_observation.factory import build_model
from magne.observation_stability.obs_feature_age_bounded35_model import install as age35
from magne.observation_stability.no_wash_variance_model import install as noQ
from scripts.experiments.J_sensor_differences import common as accepted
from scripts.experiments.J_sensor_differences.model import install as sensor_J
from scripts.experiments.J_sensor_differences.no_wash_absolute import fit_absolute_observation
from .data import build_series, DIFFERENCE_PROFILES
from .wash_absolute import install as absolute_wash
from .models import install_geometry, VARIANTS

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'results/geometry_controls'


def settings(geometry_variant, fold=1, device='cuda:0'):
    if geometry_variant not in VARIANTS:
        raise ValueError(geometry_variant)
    difference = geometry_variant in DIFFERENCE_PROFILES
    args = accepted.settings('J_two_differences' if difference else 'fresh_noQ', device)
    args.geometry_variant = geometry_variant; args.use_sensor_differences = difference
    args.seed = 2026; args.fold = int(fold)
    args.output = OUT/geometry_variant/'seed_2026'/f'fold_{fold}'
    args.epochs = 20; args.patience = 1; args.observation_warmup = 5
    args.minimum_mse_epochs = 5; args.aux_weight = 1.
    return args


def construct(relative, target_scale, variant, install_seed, model_args,
              absolute_initialization=None):
    model = noQ(age35(build_model(relative, target_scale, device='cpu', **model_args)))
    if variant in DIFFERENCE_PROFILES:
        model = sensor_J(model)
        model.simple_sensor_interface = 'production_relative10_reference11_J20'
    else:
        if absolute_initialization is None:
            raise ValueError('The absolute path needs its FIT-only calibration')
        model = absolute_wash(model, absolute_initialization)
    return install_geometry(model, variant, install_seed)


def setup(frame, washes, split, args):
    model, scaler, initialization, relative, original = accepted.setup(frame, washes, split, args)
    retained = {k: v.detach().clone() for k, v in model.state_dict().items()
        if k.startswith(('base.events.', 'base.initial_recovery.', 'memory.')) or k == 'base.install_variance_raw'}
    absolute = None
    if not args.use_sensor_differences:
        absolute = fit_absolute_observation(frame, split['fit'], scaler)
        model = absolute_wash(model, absolute)
        initialization = absolute
    else:
        model.simple_sensor_interface = 'production_relative10_reference11_J20'
    model = install_geometry(model, args.geometry_variant, args.seed+101)
    if any(not torch.equal(v, model.state_dict()[k]) for k, v in retained.items()):
        raise AssertionError('Operator installation altered retained wash/installation tensors')
    model.simple_absolute_initialization = copy.deepcopy(absolute)
    audit = dict(geometry_variant=args.geometry_variant, from_scratch=True,
        no_weights_inherited=True, parameters=sum(p.numel() for p in model.parameters()),
        use_sensor_differences=args.use_sensor_differences,
        Gaussian_state_dimension=11 if args.use_sensor_differences else 1,
        raw_sensor_observation_dimension=10, observation_condition_dimension=35,
        background_condition_dimension=11, wash_modes=4, event_outputs=5,
        sensor_J_input_dimension=20 if args.use_sensor_differences else 0,
        independent_wash_variance=False, metadata_event_memory_and_install_tensors_exact=True,
        simple_sensor_interface=model.simple_sensor_interface,
        absolute_observation_initialization=absolute,
        original_initialization_audit=original,
        geometry_audit=model.simple_geometry_audit)
    return model, scaler, initialization, relative, audit


def series_for(variant, frame, washes, scaler, device):
    return build_series(frame, washes, scaler, device, variant)
