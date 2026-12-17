"""Fixed D1/W2 geometry with statistical reference calibration and wash J."""
from __future__ import annotations

import copy
from dataclasses import dataclass, asdict
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from magne.ablations.structural.features import CommonQuantileCoordinates
from magne.data.access import TARGET
from magne.data.scaling import Scaler
from magne.joint_observation.filter import scan
from magne.joint_observation.factory import build_model
from magne.joint_observation.history import robust_sensors
from magne.observation_stability.obs_feature_age_bounded35_model import homogeneous_lift, install as age35
from magne.observation_stability.no_wash_variance_model import install as noQ
from scripts.experiments.J_sensor_differences import common as native
from scripts.experiments.final_validation_benchmark.models import moment_only, wasserstein2
from scripts.experiments.shared_observation_geometry.shared_model import preserve_rng
from . import data

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'results/statistical_difference_geometry'
FAMILY = 'statistical_difference_geometry_v1'
VARIANTS = ('wasserstein2', 'only_d1')
AUXILIARY = 'scripts.experiments.statistical_difference_geometry.objective.EventLocalObjective'


def statistical_differences(batch):
    return batch['statistical_differences']


def compensation(self, batch):
    return torch.tanh(self.sensor_jump(statistical_differences(batch)).squeeze(-1))


def fit_statistical_observation(frame, engines, scaler):
    differences, margins, weights, counts = [], [], [], {}
    for engine, rows in frame[frame.physical_engine_id.isin(engines)].groupby('physical_engine_id', sort=True):
        rows = rows.sort_values(['observation_datetime', 'installation_id'])
        x = robust_sensors(rows, scaler)[0]
        z, _ = data.causal_coordinates(x, rows.installation_id.to_numpy())
        y = rows[TARGET].to_numpy(float)/scaler.target_scale
        if len(y) < 2:
            raise ValueError('Each FIT engine requires more than its initial reference')
        differences.append(z[1:].astype(float)-z[0].astype(float))
        margins.append(y[1:]-y[0])
        weights.append(np.full(len(y)-1, 1./(len(y)-1)))
        counts[str(engine)] = len(y)
    if set(counts) != set(map(str, engines)):
        raise ValueError('Every declared FIT engine must participate in calibration')
    x, y, w = np.concatenate(differences), np.concatenate(margins), np.concatenate(weights)
    w /= w.sum()
    h = (w*y)@x/max(float(w@(y*y)), 1e-8)
    residual = x-y[:, None]*h
    covariance = .5*(residual.T@(w[:, None]*residual))+np.eye(20)*1e-3
    return dict(sensitivity=h.tolist(), covariance=covariance.tolist(), fit_metadata=dict(
        engines=sorted(counts), rows_per_engine=counts, fit_uses_nonFIT_engines=False,
        engine_equal_weight=True, observation='current causal moment20 minus singleton physical initial moment20',
        target='normalized margin change from physical initial reference',
        covariance='half difference-residual covariance plus original 1e-3 numerical ridge',
        reference_uses_future_observations=False))


def observation_parameters(self, batch, amp=False):
    data.assert_model_batch(batch, self.statistical_variant)
    b, t = batch['active'].shape
    values = batch['sequence_statistics']
    sequence = values.reshape(-1, 10, values.shape[-2], values.shape[-1])
    ages = batch['sequence_age'].reshape(b*t, -1)
    valid = batch['valid'].reshape_as(ages)
    nonempty = batch['active'].reshape(-1)&valid.any(-1)
    feature = values.new_zeros((b*t, self.hidden_dim))
    with torch.autocast(device_type=values.device.type, dtype=torch.bfloat16, enabled=amp):
        if bool(nonempty.any()):
            feature[nonempty] = self.encoder(sequence[nonempty], ages[nonempty], valid[nonempty]).float()
    feature = feature.reshape(b, t, -1)
    context = homogeneous_lift(torch.cat([feature, batch['initial'][..., None], batch['age'][..., None]], -1))
    offset = self.offset(context)
    sensitivity = self.sensitivity[None, None]+self.sensitivity_delta(context)
    scale = F.softplus(self.noise_scale(context).squeeze(-1))+1e-4
    indices = self.covariance_indices
    raw = self.covariance_raw.new_zeros((20, 20)).index_put((indices[0], indices[1]), self.covariance_raw)
    lower = torch.tril(raw, diagonal=-1)+torch.diag(F.softplus(raw.diagonal())+1e-4)
    base_cov = lower@lower.T+torch.eye(20, device=raw.device)*1e-5
    mask = batch['sensor_valid'].to(raw.dtype)
    noise = scale[..., None, None]*base_cov[None, None]
    noise = noise*mask[..., :, None]*mask[..., None, :]+torch.diag_embed(1.-mask)
    identity = torch.eye(20, device=raw.device)[None, None].expand(b, t, -1, -1)
    h = torch.cat([sensitivity[..., None], identity], -1)*mask[..., None]
    y = (batch['x']-batch['initial_x'][:, None]-offset)*mask
    previous = torch.cat([batch['previous_x'][:, None], batch['x'][:, :-1]], 1)
    return y, h, noise, base_cov, None, previous


def observation_loss(self, batch, amp=False):
    y, h, noise, covariance, _, _ = self.observation_parameters(batch, amp)
    delta = batch['target']-batch['initial']
    residual = y-h[..., 0]*delta[..., None]
    mask = batch['sensor_valid'].to(y.dtype)
    reference = covariance[None, None]*mask[..., :, None]*mask[..., None, :]
    chol = torch.linalg.cholesky(noise+reference)
    whitened = torch.linalg.solve_triangular(chol, residual[..., None], upper=False).squeeze(-1)
    return .5*(whitened.square().sum(-1)+2*torch.log(chol.diagonal(dim1=-2, dim2=-1)).sum(-1))/20.


def forward(self, batch, state=None, amp=False):
    base = self.base
    y, h, noise, base_cov, _, previous = base.observation_parameters(batch, amp)
    condition = base.process_condition(previous, batch['initial'])
    drift = base.drift(condition).squeeze(-1)/base.target_scale
    process = (F.softplus(base.process(condition).squeeze(-1))+.001)/base.target_scale**2
    immediate, variance, amplitude = base.event_terms(batch)
    delayed = (self.memory.transition(batch['event_age'])@amplitude[..., None]).squeeze(-1)
    mask = batch['event_mask']
    jump = ((immediate+(amplitude-delayed).sum(-1))*mask).sum(-1)
    gate = (mask.sum(-1)>0)&batch['active']&(batch['known']<.5)
    jump = jump+torch.where(gate, self.sensor_compensation(batch), torch.zeros_like(jump))
    injection = (delayed*mask[..., None]).sum(-2)
    jump_var = (variance*mask).sum(-1)+batch['reinstall']*F.softplus(base.install_variance_raw)/base.target_scale**2
    if state is None:
        b = y.size(0)
        mean = y.new_zeros((b, 21))
        upper = y.new_zeros((b, 1, 21))
        lower = torch.cat([y.new_zeros((b, 20, 1)), base_cov[None].expand(b, -1, -1)], -1)
        state = mean, torch.cat([upper, lower], -2), base.initial_memory(batch)
    output = scan(y, h, noise, drift, process, jump, injection, jump_var, batch['dt'],
                  self.memory.transition(batch['dt']), batch['initial'], batch['known'], batch['active'], *state)
    numerator = torch.cholesky_solve(h[..., :1], torch.linalg.cholesky(noise))
    information = (h[..., 0]*numerator[..., 0]).sum(-1)
    measurement = batch['initial']+(y*numerator[..., 0]).sum(-1)/information.clamp_min(1e-8)
    return output[:3], output[3:], measurement


def install(model, initialization, variant, install_seed):
    if variant not in VARIANTS or hasattr(model, 'sensor_jump'):
        raise ValueError('Install once on a fresh, no-variance model')
    base = model.base
    device, dtype = base.sensitivity.device, base.sensitivity.dtype
    source = base.encoder.backbone
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(install_seed)
        base.encoder = (wasserstein2.DistributionEncoder(source) if variant == 'wasserstein2'
                        else moment_only.MomentEncoder(source))
        for name, size in [('offset', 20), ('sensitivity_delta', 20), ('noise_scale', 1)]:
            old = getattr(base, name)
            head = nn.Linear(35, size, device=device, dtype=dtype)
            with torch.no_grad():
                head.weight.zero_(); head.bias.zero_()
                if name == 'noise_scale':
                    head.bias.copy_(old.bias)
            setattr(base, name, head)
        base.control = nn.Sequential(nn.Linear(21, 24, device=device, dtype=dtype), nn.Tanh())
        width = 40 if variant == 'only_d1' else 40+20*CommonQuantileCoordinates(10).feature_dim
        model.sensor_jump = nn.Linear(width, 1, bias=False, device=device, dtype=dtype)
        with torch.no_grad():
            model.sensor_jump.weight.zero_()
    base.sensitivity = nn.Parameter(torch.tensor(initialization['sensitivity'], device=device, dtype=dtype))
    covariance = torch.tensor(initialization['covariance'], device=device, dtype=dtype)
    chol = torch.linalg.cholesky(covariance-torch.eye(20, device=device)*1e-5)
    positive = chol.diagonal()-1e-4
    if not bool((positive > 0).all()):
        raise ValueError('Statistical covariance is below the original numerical floor')
    raw = torch.tril(chol, diagonal=-1)+torch.diag(positive+torch.log(-torch.expm1(-positive)))
    base.covariance_indices = torch.tril_indices(20, 20, device=device)
    base.covariance_raw = nn.Parameter(raw[base.covariance_indices[0], base.covariance_indices[1]])
    base.statistical_variant = variant
    base.observation_parameters = MethodType(observation_parameters, base)
    base.observation_loss = MethodType(observation_loss, base)
    model.sensor_compensation = MethodType(compensation, model)
    model.forward = MethodType(forward, model)
    model.use_sensor_compensation = True
    model.statistical_geometry_audit = dict(
        experiment_family=FAMILY, variant=variant, input_boundary='moments20; W2 additionally exact empirical quantiles',
        observation_dimension=20, Gaussian_state_dimension=21, raw_sensor_difference=False,
        raw_sensor_Gaussian=False, raw_sensor_process=False, learned_ordered_matching=False,
        compensation_dimension=width, compensation='tanh(single zero-initialized bias-free linear head)',
        initial_reference='physical first singleton; no future records or new margin anchors',
        auxiliary_class_path=AUXILIARY, metadata_wash_and_p4_memory_retained=True,
        independent_wash_variance=False, parameters=sum(p.numel() for p in model.parameters()))
    # The twenty statistical coordinates can have very different variances.
    # Use full float32 products in Gaussian algebra, rather than TF32 rounding.
    # Neural encoder autocast remains the accepted bfloat16 setting.
    torch.set_float32_matmul_precision('highest')
    model.statistical_geometry_audit['Gaussian_matmul_precision'] = 'highest'
    audit_model(model, variant)
    return model


def audit_model(model, variant):
    base = model.base
    width = 40 if variant == 'only_d1' else 40+20*CommonQuantileCoordinates(10).feature_dim
    if base.sensitivity.numel() != 20 or base.control[0].in_features != 21:
        raise AssertionError('Raw10 observation or background bypass survives')
    if base.encoder.backbone.patch_embedding.input_dim != (2 if variant == 'only_d1' else 34):
        raise AssertionError('Unexpected allowed historical coordinates')
    for module in [b.time_attention for b in base.encoder.backbone.blocks]+[base.encoder.backbone.current_pool]:
        if any(True for _ in module.kernel.parameters()) or hasattr(module.kernel, 'content') or hasattr(module, 'history_kernel'):
            raise AssertionError('Learned ordered matching was restored')
    if model.sensor_jump.in_features != width or base.events[-1].out_features != 5 or base.modes != 4:
        raise AssertionError('Compensation width or retained event structure changed')
    if hasattr(base, 'history') or hasattr(base, 'observation_context'):
        raise AssertionError('Retired long-history bypass was restored')
    return True


@dataclass(frozen=True)
class ModelSpec:
    variant: str
    family: str = FAMILY
    modes: int = 4
    scan_kind: str = 'relative_statistical_wash'
    gaussian_state_dimension: int = 21
    observation_dimension: int = 20
    use_sensor_differences: bool = True  # Statistical differences; explicit custom auxiliary.
    auxiliary_class_path: str = AUXILIARY

    def describe(self):
        return dict(asdict(self), sensor_information='mean/std and their causal reference differences'+
                    ('; exact empirical quantiles and quantile differences' if self.variant == 'wasserstein2' else ''),
                    raw_sensor_difference=False, observation_warmup=5, auxiliary_weight=1.)

    def settings(self, seed=2026, fold=1, device='cpu'):
        if seed not in (2026, 2027, 2028, 2029, 2030) or fold not in (1, 2, 3, 4):
            raise ValueError('Retain the original five seeds and four folds')
        args = native.settings('fresh_noQ', device)
        args.seed, args.fold = seed, fold
        args.benchmark_variant = args.geometry_variant = self.variant
        args.use_sensor_differences, args.aux_weight = True, 1.
        args.epochs, args.patience, args.minimum_mse_epochs, args.observation_warmup = 20, 5, 5, 5
        args.output = OUT/self.variant/f'seed_{seed}/fold_{fold}'
        if torch.device(device).type == 'cpu':
            args.amp = False
        return args

    def setup(self, frame, washes, split, args):
        args.variant = 'fresh_noQ'
        args.use_sensor_differences, args.aux_weight = True, 1.
        model, scaler, _, relative, original = native.setup(frame, washes, split, args)
        initialization = fit_statistical_observation(frame, split['fit'], scaler)
        model = install(model, initialization, self.variant, args.seed+101)
        return model, scaler, initialization, relative, dict(model.statistical_geometry_audit,
            from_scratch=True, inherited_weights=False, all_fit_scaler_train_only=True,
            initialization=initialization, native_fresh_scaffold=original)

    def series_for(self, frame, washes, scaler, device):
        return data.build_series(frame, washes, scaler, device, self.variant)

    build_series = series_for
    batch_chunk = staticmethod(data.batch_chunk)

    def model_args(self, model, args):
        return dict(modes=4, dropout=0., hidden_dim=model.base.hidden_dim,
                    depth=len(model.base.encoder.backbone.blocks), geometry_beta=float(args.geometry_beta),
                    clock_units=model.base.observation_clock_scale.detach().cpu().tolist())

    def checkpoint_metadata(self, model, args):
        return dict(experiment_family=FAMILY, geometry_variant=self.variant, order=4,
                    native_scan_kind=self.scan_kind, use_sensor_differences=True,
                    gaussian_state_dimension=21, observation_dimension=20,
                    statistical_geometry_audit=copy.deepcopy(model.statistical_geometry_audit))

    def audit(self, model):
        return audit_model(model, self.variant)

    def construct(self, saved, device='cpu'):
        if saved.get('experiment_family') != FAMILY or saved.get('benchmark_variant') != self.variant:
            raise ValueError('Checkpoint identity differs from the statistical-difference model')
        scaler = Scaler(**saved['scaler'])
        with preserve_rng():
            model = noQ(age35(build_model(saved['relative_observation_initialization'], scaler.target_scale,
                                         device='cpu', **saved['model_args'])))
            model = install(model, saved['observation_initialization'], self.variant, saved['seed']+101)
            model.load_state_dict(saved['state_dict'], strict=True)
        if sum(p.numel() for p in model.parameters()) != saved['parameters']:
            raise AssertionError('Restored parameter count differs')
        audit_model(model, self.variant)
        return model.to(device).eval(), scaler, saved


def get_spec(variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    return ModelSpec(variant)
