"""Fixed W2/D1 history encoders with an initial-margin Gaussian reference.

The raw history is used only by a deterministic patch-statistic transform.
Learned history modules receive moments, or moments plus empirical quantiles.
The Gaussian uses current absolute sensors and starts from the known margin.
Wash dynamics use event metadata; no sensor-difference jump or reference-error
state is constructed. Legacy v1 checkpoints retain their own read-only loader.
"""
from __future__ import annotations

import contextlib
import copy
from dataclasses import dataclass, asdict
import hashlib
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from magne.ablations.structural.features import CommonQuantileCoordinates
from magne.data.scaling import Scaler
from magne.joint_observation import data as native_data
from magne.joint_observation.factory import build_model as build_native_model
from magne.observation_stability.obs_feature_age_bounded35_model import install as age35
from magne.observation_stability.no_wash_variance_model import install as noQ
from scripts.experiments.J_sensor_differences import common as native
from scripts.experiments.J_sensor_differences.model import install as install_J
from scripts.experiments.J_sensor_differences.no_wash_absolute import fit_absolute_observation
from scripts.experiments.geometry_simple_controls.wash_absolute import install as absolute_wash
from scripts.experiments.final_validation_benchmark.models import moment_only as formal_D1
from scripts.experiments.final_validation_benchmark.models import wasserstein2 as formal_W2
from scripts.experiments.geometry_simple_controls.models.common import NoBiasTimeAttention, NoBiasCurrentPooling
from . import data as initial_margin_data


ROOT = Path(__file__).resolve().parents[3]
FAMILY = 'initial_margin_geometry_v2'
SCHEMA = 'fixed_distribution_history_initial_margin_absolute_observation_v2'
LEGACY_FAMILY = 'shared_observation_geometry_v1'
LEGACY_SCHEMA = 'fixed_distribution_history_shared_MAGNE_observation_J_v1'
OUT = ROOT / 'results/initial_margin_geometry'
VARIANTS = ('wasserstein2', 'only_d1')
SEEDS = (2026, 2027, 2028, 2029, 2030)
FOLDS = (1, 2, 3, 4)
METADATA_AUXILIARY = 'scripts.experiments.event_local_response.objective.EventLocalObjective'


@contextlib.contextmanager
def preserve_rng():
    state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(state[0])
        np.random.set_state(state[1])


def state_digest(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str((tuple(value.shape), value.dtype)).encode())
        h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class StatisticalHistoryEncoder(nn.Module):
    """Nonlearned history boundary followed by the existing fixed-score model."""
    def __init__(self, source, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.patch_size, self.stride = source.temporal_patch_size, source.temporal_patch_stride
        if (self.patch_size, self.stride) != (formal_D1.PATCH_SIZE, formal_D1.STRIDE):
            raise ValueError('Retain the native ten-record, half-overlapping patch grid')
        self.quantiles = CommonQuantileCoordinates(self.patch_size) if variant == 'wasserstein2' else None
        self.backbone = (formal_W2.DistributionBackbone(source) if self.quantiles is not None
                         else formal_D1.MomentBackbone(source))

    def coordinates(self, sequence, age, valid):
        """Raw order cannot cross this deterministic empirical-coordinate boundary."""
        if sequence.ndim != 3 or age.shape != valid.shape or sequence.shape[::2] != age.shape:
            raise ValueError('Expected history[B,V,W], age/valid[B,W]')
        if sequence.shape[-1] < self.patch_size:
            raise ValueError('The fixed input window must contain at least one patch')
        with torch.autocast(device_type=sequence.device.type, enabled=False):
            dtype = torch.float64 if sequence.dtype == torch.float64 else torch.float32
            values = sequence.to(dtype).unfold(-1, self.patch_size, self.stride)
            mask = valid.bool().unfold(-1, self.patch_size, self.stride)
            clean = torch.where(mask[:, None], values, torch.zeros_like(values))
            count = mask.sum(-1).clamp_min(1).to(dtype)[:, None]
            mean = clean.sum(-1) / count
            centered = torch.where(mask[:, None], values-mean[..., None], torch.zeros_like(values))
            variance = centered.square().sum(-1) / count
            present = mask.any(-1)
            statistics = torch.stack([mean, (variance+formal_D1.EPSILON).sqrt()], -1)
            statistics = statistics * present[:, None, :, None]
            if self.quantiles is not None:
                q = self.quantiles(values, mask[:, None])
                statistics = torch.cat([statistics, q], -1)
            patch_age = age.unfold(-1, self.patch_size, self.stride).masked_fill(~mask, -1.).max(-1).values.clamp_min(0.)
        return statistics, patch_age, present

    def forward(self, sequence, age, valid):
        statistics, patch_age, present = self.coordinates(sequence, age, valid)
        exposure = patch_age.new_zeros((*patch_age.shape, 0))
        return self.backbone(statistics, patch_age, exposure, present, return_feature=True)[0]


def audit_model(model, variant, *, legacy=False):
    if variant not in VARIANTS:
        raise ValueError(variant)
    base = model.base
    encoder = base.encoder
    if not isinstance(encoder, StatisticalHistoryEncoder) or encoder.variant != variant:
        raise AssertionError('The declared statistical history boundary is missing')
    expected = 2 if variant == 'only_d1' else 2+CommonQuantileCoordinates(encoder.patch_size).feature_dim
    if encoder.backbone.patch_embedding.input_dim != expected:
        raise AssertionError('Unexpected history information width')
    matchers = [b.time_attention for b in encoder.backbone.blocks] + [encoder.backbone.current_pool]
    for index, module in enumerate(matchers):
        cls = NoBiasCurrentPooling if index == len(matchers)-1 else NoBiasTimeAttention
        if not isinstance(module, cls) or hasattr(module, 'history_kernel'):
            raise AssertionError('Learned matching time bias was reintroduced')
        if any(True for _ in module.kernel.parameters()) or hasattr(module.kernel, 'content'):
            raise AssertionError('The fixed operator regained learned r/content matching')
    if base.sensitivity.numel() != 10 or base.control[0].in_features != 11:
        raise AssertionError('The common raw ten-sensor observation/process was changed')
    if base.offset.in_features != 35 or base.offset.out_features != 10:
        raise AssertionError('Retain the f32+m0+age lifted condition heads')
    if base.modes != 4 or base.events[-1].out_features != 5:
        raise AssertionError('Retain the four-state response and no-variance wash writer')
    if legacy:
        if not hasattr(model, 'sensor_jump') or tuple(model.sensor_jump.weight.shape) != (1, 20):
            raise AssertionError('Legacy J20 checkpoint structure changed')
        if not getattr(model, 'use_sensor_compensation', False):
            raise AssertionError('Legacy J20 compensation is disabled')
    else:
        from scripts.experiments.J_sensor_differences.no_wash_absolute import (
            absolute_observation_parameters, absolute_observation_loss,
        )
        from scripts.experiments.geometry_simple_controls.wash_absolute import forward
        if hasattr(model, 'sensor_jump') or getattr(model, 'use_sensor_compensation', False):
            raise AssertionError('A sensor-difference jump was retained')
        if base.observation_parameters.__func__ is not absolute_observation_parameters:
            raise AssertionError('Use the current-only absolute sensor likelihood')
        if base.observation_loss.__func__ is not absolute_observation_loss or model.forward.__func__ is not forward:
            raise AssertionError('Absolute-margin likelihood or wash recursion changed')
        if not hasattr(model, 'absolute_observation_initialization'):
            raise AssertionError('FIT-only absolute sensor calibration is missing')
    if hasattr(base, 'history') or hasattr(base, 'observation_context'):
        raise AssertionError('An obsolete historical-summary branch was restored')
    return True


def install_history(model, variant, install_seed, *, legacy=False):
    """Replace only this instance's history encoder, preserving every outer tensor."""
    if hasattr(model, 'shared_observation_geometry_audit'):
        raise ValueError('History encoder already replaced')
    prefix = 'base.encoder.'
    outer = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith(prefix)}
    outer_parameters = {k: id(v) for k, v in model.named_parameters() if not k.startswith(prefix)}
    source = model.base.encoder.backbone
    before_parameters = sum(p.numel() for p in model.parameters())
    old_encoder_parameters = sum(p.numel() for p in model.base.encoder.parameters())
    device = next(source.parameters()).device
    # Construct on CPU so installing this encoder never consumes CUDA RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(install_seed)+(variant == 'wasserstein2'))
        replacement = StatisticalHistoryEncoder(copy.deepcopy(source).cpu(), variant).to(device)
    model.base.encoder = replacement
    current = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith(prefix)}
    if current.keys() != outer.keys() or any(not torch.equal(v, current[k]) for k, v in outer.items()):
        raise AssertionError('An outer MAGNE tensor changed during history replacement')
    parameters = dict(model.named_parameters())
    if any(id(parameters[k]) != v for k, v in outer_parameters.items()):
        raise AssertionError('An outer MAGNE Parameter was replaced')
    model.shared_observation_geometry_audit = dict(
        schema=LEGACY_SCHEMA if legacy else SCHEMA,
        experiment_family=LEGACY_FAMILY if legacy else FAMILY, variant=variant,
        historical_information='mu/std+empirical quantiles' if variant == 'wasserstein2' else 'mu/std only',
        learned_temporal_matching=False, learned_matching_time_bias=False,
        ordered_raw_history_content=False, sensor_channel_attention_retained=True,
        current_raw10_Gaussian=True, Gaussian_state_dimension=11 if legacy else 1,
        reference_error_coordinates=10 if legacy else 0, raw_sensor_difference_J20=legacy,
        known_initial_margin_reference=True,
        background_process='previous raw10 sensors and known initial margin',
        observation_condition='statistical_history_feature32 + initial margin + installation age; homogeneous lift34->35',
        wash_memory_order=4, independent_wash_variance=False,
        metadata_wash_and_native_J_event_objective_retained=True,
        auxiliary_class_path=('scripts.experiments.J_sensor_differences.objective.EventLocalObjective'
                              if legacy else METADATA_AUXILIARY),
        outer_tensors_bitwise_unchanged=True, outer_parameters_identical=True,
        outer_state_sha256=state_digest(outer), full_MAGNE_parameters_before=before_parameters,
        encoder_parameters_before=old_encoder_parameters,
        encoder_parameters_after=sum(p.numel() for p in model.base.encoder.parameters()),
        parameters=sum(p.numel() for p in model.parameters()), geometry_install_seed=int(install_seed),
        inference_boundary=('legacy relative10 Gaussian11/J20' if legacy else
                            'fixed statistical history; absolute10 Gaussian1 initialized at m0; metadata-only wash'),
    )
    audit_model(model, variant, legacy=legacy)
    return model


def build_initial_margin_model(relative, absolute, target_scale, variant, install_seed, model_args):
    """Construct the no-difference estimator; never adapt a trained J20 model."""
    if absolute is None:
        raise ValueError('FIT-only absolute observation calibration is required')
    model = noQ(age35(build_native_model(relative, target_scale, device='cpu', **model_args)))
    return install_history(absolute_wash(model, absolute), variant, install_seed)


def model_arguments(model, args):
    return dict(modes=4, dropout=0., hidden_dim=model.base.hidden_dim,
                depth=len(model.base.encoder.backbone.blocks), geometry_beta=float(args.geometry_beta),
                clock_units=model.base.observation_clock_scale.detach().cpu().tolist())


@dataclass(frozen=True)
class ModelSpec:
    variant: str
    family: str = FAMILY
    modes: int = 4
    scan_kind: str = 'absolute_wash'
    gaussian_state_dimension: int = 1
    observation_dimension: int = 10
    sensor_differences: bool = False
    observation_warmup: int = 5
    auxiliary_weight: float = 1.
    auxiliary_class_path: str = METADATA_AUXILIARY

    @property
    def use_sensor_differences(self):
        return False

    @property
    def trainable_this_round(self):
        return True

    def describe(self):
        return dict(asdict(self), sensor_information=('fixed W2 mu/std/q history' if self.variant == 'wasserstein2'
                    else 'fixed D1 mu/std history')+'; absolute10 Gaussian1, m0 reference, metadata wash')

    def settings(self, seed=2026, fold=1, device='cpu'):
        if seed not in SEEDS or fold not in FOLDS:
            raise ValueError('Retain the original fixed seeds and four folds')
        args = native.settings('fresh_noQ', device)
        args.seed, args.fold = int(seed), int(fold)
        args.benchmark_variant = args.geometry_variant = self.variant
        args.use_sensor_differences = False
        args.epochs, args.patience, args.minimum_mse_epochs = 20, 5, 5
        args.observation_warmup, args.aux_weight = 5, 1.
        args.selection_metric = 'engine_macro_validation_mse'
        args.output = OUT/self.variant/f'seed_{seed}/fold_{fold}'
        if torch.device(device).type == 'cpu':
            args.amp = False
        return args

    def setup(self, frame, washes, split, args):
        args.variant = 'fresh_noQ'
        args.benchmark_variant = args.geometry_variant = self.variant
        args.use_sensor_differences, args.aux_weight = False, 1.
        model, scaler, initialization, relative_init, original_audit = native.setup(frame, washes, split, args)
        initialization = fit_absolute_observation(frame, split['fit'], scaler)
        model = absolute_wash(model, initialization)
        model = install_history(model, self.variant, int(args.seed)+101)
        audit = dict(model.shared_observation_geometry_audit,
                     native_constructor_before_history_replacement=original_audit,
                     all_fit_scaler_train_only=True, no_weights_inherited=True,
                     initialization_kind='from_scratch', auxiliary_weight=1.)
        return model, scaler, initialization, relative_init, audit

    def series_for(self, frame, washes, scaler, device):
        return initial_margin_data.build_series(frame, washes, scaler, device)

    build_series = series_for

    def batch_chunk(self, series, engines, offset, chunk, window):
        return initial_margin_data.batch_chunk(series, engines, offset, chunk, window)

    def model_args(self, model, args):
        return model_arguments(model, args)

    def checkpoint_metadata(self, model, args):
        return dict(experiment_family=FAMILY, benchmark_variant=self.variant,
                    geometry_variant=self.variant, model_args=self.model_args(model, args),
                    geometry_install_seed=int(args.seed)+101, gaussian_state_dimension=1,
                    observation_dimension=10, native_scan_kind=self.scan_kind, order=4,
                    use_sensor_differences=False,
                    shared_observation_geometry_audit=copy.deepcopy(model.shared_observation_geometry_audit))

    def audit(self, model):
        return audit_model(model, self.variant)

    def construct(self, saved, device='cpu'):
        family = saved.get('experiment_family')
        if family not in (FAMILY, LEGACY_FAMILY) or saved.get('benchmark_variant') != self.variant:
            raise ValueError('Checkpoint model family/variant does not match this implementation')
        legacy = family == LEGACY_FAMILY
        scaler = Scaler(**saved['scaler'])
        with preserve_rng():
            seed = int(saved.get('geometry_install_seed', int(saved['seed'])+101))
            if legacy:
                model = build_native_model(saved['relative_observation_initialization'], scaler.target_scale,
                                           device='cpu', **saved['model_args'])
                model = install_history(install_J(noQ(age35(model))), self.variant, seed, legacy=True)
            else:
                if saved.get('use_sensor_differences') is not False or saved.get('gaussian_state_dimension') != 1:
                    raise ValueError('Initial-margin checkpoint declares a difference/reference state')
                model = build_initial_margin_model(saved['relative_observation_initialization'],
                    saved['observation_initialization'], scaler.target_scale, self.variant, seed,
                    saved['model_args'])
            model.load_state_dict(saved['state_dict'], strict=True)
        actual = model.state_dict()
        if actual.keys() != saved['state_dict'].keys() or any(not torch.equal(actual[k].detach().cpu(), v.detach().cpu()) for k, v in saved['state_dict'].items()):
            raise AssertionError('New native reconstruction changed checkpoint tensors')
        if sum(p.numel() for p in model.parameters()) != saved['parameters']:
            raise AssertionError('Restored parameter count differs')
        audit_model(model, self.variant, legacy=legacy)
        return model.to(device).eval(), scaler, saved


def get_spec(variant):
    if variant not in VARIANTS:
        raise ValueError('Only the two approved fixed-geometry controls are supported')
    return ModelSpec(variant)


def construct(saved, device='cpu'):
    return get_spec(saved['benchmark_variant']).construct(saved, device)


def settings(variant, fold=1, device='cuda:0', seed=2026):
    return get_spec(variant).settings(seed, fold, device)


def setup(frame, washes, split, args):
    return get_spec(args.benchmark_variant).setup(frame, washes, split, args)


def series_for(variant, frame, washes, scaler, device):
    return get_spec(variant).series_for(frame, washes, scaler, device)


batch_chunk = initial_margin_data.batch_chunk
