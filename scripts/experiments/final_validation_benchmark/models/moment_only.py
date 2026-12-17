"""Moment-only D1 control for the final validation benchmark.

Every sensor path receives only patch means and population standard deviations.
This is the mean marginal Gaussian W2-squared (location-scale-only) control.
Raw repaired measurements are consumed only by the nonlearned data transform;
they are removed from the batch before the model is called.
"""
from __future__ import annotations

import copy
import math
from types import MethodType

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from magne.data.access import TARGET
from magne.joint_observation.factory import build_model
from magne.joint_observation.history import robust_sensors
from magne.observation_stability.obs_feature_age_bounded35_model import (
    homogeneous_lift, install as age35,
)
from magne.observation_stability.no_wash_variance_model import install as noQ
from scripts.experiments.J_sensor_differences import common as accepted
from scripts.experiments.geometry_core_current.models.common import (
    EPSILON, PatchBundle, KernelBase, patch_pairs,
)
from scripts.experiments.geometry_simple_controls import data as source_data
from scripts.experiments.geometry_simple_controls.models.common import (
    NoBiasCurrentPooling, NoBiasTimeAttention,
)
from scripts.experiments.geometry_simple_controls.wash_absolute import forward as absolute_wash_forward

VARIANT = 'only_d1'
CANONICAL_VARIANT = 'moment_only_d1'
PATCH_SIZE = 10
STRIDE = 5
PROFILE = dict(
    family=CANONICAL_VARIANT,
    distance='mean marginal Gaussian W2 squared = mean[(delta mean)^2 + (delta std)^2]',
    sensor_information='patch population mean and regularized population std only',
    sensor_observation_dimension=20, Gaussian_state_dimension=1,
    learned_temporal_matching=False, quantiles=False, ordered_sensor_content=False,
    raw_sensor_Gaussian=False, raw_reference_error_states=False,
    sensor_difference_J=False, independent_wash_variance=False,
    metadata_wash_and_memory_retained=True,
    exactly_identical_to_marginal_Gaussian_W2_squared=True,
)


class Kernel(KernelBase):
    VARIANT = CANONICAL_VARIANT

    def forward(self, tokens, ages, valid, patches, query_index=None, diagnostics=False):
        distance = patch_pairs(patches.moment_distance, query_index).expand(
            -1, tokens.shape[1], self.heads, -1, -1)
        return self.finish(distance, diagnostics, moment=distance)


def moments(values, valid):
    """Nonlearned population moments; last axis holds sample values."""
    weights = valid.to(values.dtype)
    while weights.ndim < values.ndim:
        weights = weights.unsqueeze(-2)
    count = weights.sum(-1).clamp_min(1.)
    mu = (values*weights).sum(-1)/count
    variance = ((values-mu[..., None]).square()*weights).sum(-1)/count
    present = valid.any(-1)
    while present.ndim < mu.ndim:
        present = present.unsqueeze(-1)
    return torch.stack([mu, (variance+EPSILON).sqrt()], -1)*present[..., None]


class MomentEmbedding(nn.Module):
    def __init__(self, hidden, prototype):
        super().__init__()
        self.input_dim = 2
        self.projection = nn.Linear(2, hidden, device=prototype.device, dtype=prototype.dtype)

    def encode(self, values, valid):
        if values.ndim != 4 or values.shape[-1] != 2:
            raise ValueError('Only [batch, sensor, patch, mean/std] is accepted')
        mean, scale = values.unbind(-1)
        means, scales = mean.transpose(1, 2), scale.transpose(1, 2)
        distance = ((means[:, :, None]-means[:, None, :]).square()+
                    (scales[:, :, None]-scales[:, None, :]).square()).mean(-1)
        bundle = PatchBundle(means, scales, None, distance, None, None, None, values, valid)
        token = self.projection(values)*valid[:, None, :, None].to(values.dtype)
        return token, bundle


class MomentBackbone(nn.Module):
    """Fixed moment matching; all Values/residuals are also moment functions."""
    def __init__(self, source):
        super().__init__()
        for name in ('embedding_dim', 'num_sensors', 'num_variables', 'temporal_patch_size',
                     'temporal_patch_stride', 'exposure_dim', 'readout', 'output_mode'):
            setattr(self, name, getattr(source, name))
        self.variant = CANONICAL_VARIANT
        self.patch_embedding = MomentEmbedding(self.embedding_dim, next(source.parameters()))
        self.blocks = copy.deepcopy(source.blocks)
        for block, original in zip(self.blocks, source.blocks):
            block.time_attention = NoBiasTimeAttention(original.time_attention, Kernel(original.time_attention.kernel))
        self.current_pool = NoBiasCurrentPooling(source.current_pool, Kernel(source.current_pool.kernel))

    def prepare(self, values, valid):
        tokens, patches = self.patch_embedding.encode(values, valid)
        return tokens, patches, valid

    def forward(self, values, patch_age, exposure, valid, return_feature=False, **unused):
        if not return_feature or exposure.shape[-1]:
            raise ValueError('Moment-only encoder requires current readout and no exposure channel')
        tokens, patches, valid = self.prepare(values, valid)
        if not bool(valid.any(-1).all()):
            raise ValueError('Each selected history requires a nonempty patch')
        for block in self.blocks:
            tokens = block(tokens, patch_age, exposure, valid, patches)
        feature = self.current_pool(tokens, patch_age, exposure, valid, patches)
        return feature, feature.new_zeros(feature.shape[0]), feature.new_zeros((feature.shape[0], 0)), valid.float().mean(-1)


class MomentEncoder(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.backbone = MomentBackbone(source)

    def forward(self, values, age, valid):
        exposure = age.new_zeros((*age.shape, 0))
        return self.backbone(values, age, exposure, valid, return_feature=True)[0]


def observation_parameters(self, batch, amp=False):
    if any(key in batch for key in ('sequence', 'initial_x', 'raw_x')):
        raise ValueError('Raw/difference sensor fields must be removed by the moment data adapter')
    b, t = batch['active'].shape
    width = self.encoder.backbone.patch_embedding.input_dim
    sequence = batch['sequence_statistics'].reshape(-1, 10, batch['sequence_statistics'].shape[-2], width)
    age = batch['sequence_age'].reshape(-1, batch['sequence_age'].shape[-1])
    valid = batch['valid'].reshape_as(age)
    nonempty = batch['active'].reshape(-1) & valid.any(-1)
    feature = sequence.new_zeros((b*t, self.hidden_dim))
    with torch.autocast(device_type=sequence.device.type, dtype=torch.bfloat16, enabled=amp):
        if bool(nonempty.any()):
            feature[nonempty] = self.encoder(sequence[nonempty], age[nonempty], valid[nonempty]).float()
    feature = feature.reshape(b, t, -1)
    previous = torch.cat([batch['previous_x'][:, None], batch['x'][:, :-1]], 1)
    if batch['x'].shape[-1] != 20 or previous.shape[-1] != 20:
        raise ValueError('Gaussian and process inputs must both be the 20 moment coordinates')
    context = homogeneous_lift(torch.cat([feature, batch['initial'][..., None], batch['age'][..., None]], -1))
    offset = self.offset(context)
    sensitivity = self.sensitivity[None, None]+self.sensitivity_delta(context)
    scale = F.softplus(self.noise_scale(context).squeeze(-1))+1e-4
    indices = self.covariance_indices
    raw = self.covariance_raw.new_zeros((20, 20)).index_put((indices[0], indices[1]), self.covariance_raw)
    lower = torch.tril(raw, diagonal=-1)+torch.diag(F.softplus(raw.diagonal())+1e-4)
    base_cov = lower@lower.T+torch.eye(20, device=raw.device)*1e-5
    mask = batch['sensor_valid'].to(sensitivity.dtype)
    noise = scale[..., None, None]*base_cov[None, None]
    noise = noise*mask[..., :, None]*mask[..., None, :]+torch.diag_embed(1.-mask)
    return (batch['x']-offset)*mask, sensitivity[..., None]*mask[..., None], noise, base_cov, None, previous


def observation_loss(self, batch, amp=False):
    y, h, noise, _, _, _ = self.observation_parameters(batch, amp)
    residual = y-h[..., 0]*batch['target'][..., None]
    chol = torch.linalg.cholesky(noise)
    whitened = torch.linalg.solve_triangular(chol, residual[..., None], upper=False).squeeze(-1)
    return .5*(whitened.square().sum(-1)+2*torch.log(chol.diagonal(dim1=-2, dim2=-1)).sum(-1))/20.


def _install(model, initialization, install_seed):
    if hasattr(model, 'sensor_jump'):
        raise ValueError('Moment-only model must be built without a raw difference J head')
    base = model.base
    device, dtype = base.offset.weight.device, base.offset.weight.dtype
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(install_seed))
        base.encoder = MomentEncoder(base.encoder.backbone)
        for name, size in [('offset', 20), ('sensitivity_delta', 20), ('noise_scale', 1)]:
            old = getattr(base, name)
            head = nn.Linear(35, size, device=device, dtype=dtype)
            with torch.no_grad():
                head.weight.zero_(); head.bias.zero_()
                if name == 'noise_scale': head.bias.copy_(old.bias)
                if name == 'offset': head.bias.copy_(head.bias.new_tensor(initialization['intercept']))
            setattr(base, name, head)
        base.control = nn.Sequential(nn.Linear(21, 24, device=device, dtype=dtype), nn.Tanh())
    base.sensitivity = nn.Parameter(torch.tensor(initialization['sensitivity'], device=device, dtype=dtype))
    covariance = torch.tensor(initialization['covariance'], device=device, dtype=dtype)
    chol = torch.linalg.cholesky(covariance-torch.eye(20, device=device)*1e-5)
    positive = chol.diagonal()-1e-4
    if not bool((positive > 0).all()): raise ValueError('Moment covariance below numerical floor')
    raw = torch.tril(chol, diagonal=-1)+torch.diag(positive+torch.log(-torch.expm1(-positive)))
    base.covariance_indices = torch.tril_indices(20, 20, device=device)
    base.covariance_raw = nn.Parameter(raw[base.covariance_indices[0], base.covariance_indices[1]])
    base.observation_parameters = MethodType(observation_parameters, base)
    base.observation_loss = MethodType(observation_loss, base)
    model.forward = MethodType(absolute_wash_forward, model)
    model.use_sensor_compensation = False
    model.simple_sensor_interface = 'moment20_absolute_Gaussian1_metadata_wash'
    model.simple_absolute_initialization = copy.deepcopy(initialization)
    model.simple_geometry_audit = dict(PROFILE, parameters=sum(p.numel() for p in model.parameters()))
    return model


def construct(relative, target_scale, variant=VARIANT, install_seed=2127, model_args=None,
              absolute_initialization=None):
    if variant != VARIANT: raise ValueError(variant)
    if absolute_initialization is None: raise ValueError('FIT moment calibration is required')
    model = noQ(age35(build_model(relative, target_scale, device='cpu', **model_args)))
    return _install(model, absolute_initialization, install_seed)


def _numpy_causal_moments(x, installation, patch_size=PATCH_SIZE):
    values = np.zeros((len(x), 20), np.float32); start = 0
    for i in range(len(x)):
        if i and installation[i] != installation[i-1]: start = i
        past = x[max(start, i-patch_size+1):i+1].astype(np.float64)
        mu = past.mean(0); sigma = np.sqrt(((past-mu)**2).mean(0)+EPSILON)
        values[i] = np.stack([mu, sigma], -1).reshape(-1)
    return values


def fit_moment_observation(frame, engines, scaler):
    xs=[]; zs=[]; weights=[]; counts={}
    for engine, rows in frame[frame.physical_engine_id.isin(engines)].groupby('physical_engine_id', sort=True):
        rows = rows.sort_values(['observation_datetime', 'installation_id'])
        x, _ = robust_sensors(rows, scaler)
        value = _numpy_causal_moments(x, rows.installation_id.to_numpy())
        z = (rows[TARGET].to_numpy(float)-scaler.target_center)/scaler.target_scale
        if not len(z): continue
        xs.append(value.astype(float)); zs.append(z); weights.append(np.full(len(z), 1./len(z))); counts[str(engine)]=len(z)
    if set(counts) != set(map(str, engines)): raise ValueError('Every FIT engine needs moment calibration rows')
    x=np.concatenate(xs); z=np.concatenate(zs); w=np.concatenate(weights); w/=w.sum()
    design=np.column_stack([np.ones_like(z), z]); root=np.sqrt(w)
    beta, _, rank, _=np.linalg.lstsq(design*root[:, None], x*root[:, None], rcond=None)
    residual=x-design@beta
    covariance=residual.T@(w[:, None]*residual)+np.eye(20)*1e-3
    return dict(intercept=beta[0].tolist(), sensitivity=beta[1].tolist(), covariance=covariance.tolist(),
        fit_metadata=dict(engines=sorted(counts), rows_per_engine=counts, design_rank=int(rank),
            equal_total_weight_per_physical_engine=True, fit_uses_nonFIT_engines=False,
            observation='causal current-inclusive 10-record per-installation sensor population means/stds',
            moment_order='sensor0_mean,sensor0_std,...,sensor9_mean,sensor9_std',
            raw_or_quantile_features_exposed=False))


def settings(variant=VARIANT, fold=1, device='cuda:0'):
    if variant != VARIANT: raise ValueError(variant)
    args=accepted.settings('fresh_noQ', device)
    args.geometry_variant=variant; args.use_sensor_differences=False; args.fold=int(fold)
    return args


def setup(frame, washes, split, args):
    args.variant='fresh_noQ'; args.use_sensor_differences=False
    model, scaler, _, relative, audit=accepted.setup(frame, washes, split, args)
    initialization=fit_moment_observation(frame, split['fit'], scaler)
    model=_install(model, initialization, args.seed+101)
    return model, scaler, initialization, relative, dict(audit, **PROFILE,
        parameters=sum(p.numel() for p in model.parameters()), absolute_observation_initialization=initialization)


def series_for(variant, frame, washes, scaler, device):
    if variant != VARIANT: raise ValueError(variant)
    result=source_data.build_series(frame, washes, scaler, device, 'volterra2')
    for item in result.values():
        value=_numpy_causal_moments(item.values['x'].cpu().numpy(), item.frame.installation_id.to_numpy())
        item.values['moment_x']=torch.as_tensor(value, device=device)
    return result


def prepare_batch(raw, current=None, previous=None):
    """Final nonlearned boundary; no raw sensor array survives in the result."""
    out=dict(raw); sequence=out.pop('sequence'); valid=out['valid'].bool()
    values=sequence.unfold(-1, PATCH_SIZE, STRIDE)
    patch_valid=valid.unfold(-1, PATCH_SIZE, STRIDE)
    # Explicit broadcast [B,T,1,P,K], then moments -> [B,T,V,P,2].
    weights=patch_valid[:, :, None].to(values.dtype)
    count=weights.sum(-1).clamp_min(1.)
    mu=(values*weights).sum(-1)/count
    variance=((values-mu[..., None]).square()*weights).sum(-1)/count
    present=patch_valid.any(-1)
    out['sequence_statistics']=torch.stack([mu, (variance+EPSILON).sqrt()], -1)*present[:, :, None, :, None]
    out['sequence_age']=out['sequence_age'].unfold(-1, PATCH_SIZE, STRIDE).masked_fill(~patch_valid, -1.).max(-1).values.clamp_min(0.)
    out['valid']=present
    if current is None:
        values=torch.cat([sequence[..., -(PATCH_SIZE-1):], raw['x'][..., None]], -1)
        mask=torch.cat([valid[..., -(PATCH_SIZE-1):], raw['active'][..., None]], -1)
        current=moments(values, mask).flatten(-2)
    if previous is None:
        previous=moments(sequence[:, 0, :, -PATCH_SIZE:], valid[:, 0, -PATCH_SIZE:]).flatten(-2)
    out['x']=current; out['previous_x']=previous
    out['sensor_valid']=out['sensor_valid'].repeat_interleave(2, -1)
    for key in ('initial_x', 'history', 'raw_x', 'sensor_differences', 'current_minus_initial', 'current_minus_previous'):
        out.pop(key, None)
    return out


def batch_chunk(series, engines, offset, chunk, window):
    raw=source_data.batch_chunk(series, engines, offset, chunk, window)
    current=raw['x'].new_zeros((*raw['active'].shape, 20))
    previous=[]
    for row, engine in enumerate(engines):
        item=series[engine]; size=min(chunk, len(item.frame)-offset)
        if size>0: current[row, :size]=item.values['moment_x'][offset:offset+size]
        previous.append(item.values['moment_x'][max(0, min(offset-1, len(item.frame)-1))])
    return prepare_batch(raw, current, torch.stack(previous))
