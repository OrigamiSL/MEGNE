"""Empirical W2 control whose sensor inputs are distributions throughout.

Patch means/stds and exact common empirical quantile coordinates are the only
sensor information crossing the preprocessing boundary.  The temporal scores
are exact mean univariate empirical W2 squared, rather than learned matching.
No ordered raw content, sensor-difference J, or raw/reference Gaussian bypass
is retained.  The absolute Gaussian likelihood/background process use the
20 moment coordinates; its condition heads also receive past quantile features.
"""
from __future__ import annotations

import torch
from torch import nn

from magne.ablations.structural.features import CommonQuantileCoordinates
from scripts.experiments.geometry_core_current.models.common import PatchBundle
from . import moment_only as moment

VARIANT='wasserstein2'
CANONICAL_VARIANT='empirical_w2_distribution_only'
PROFILE=dict(moment.PROFILE,
    family=CANONICAL_VARIANT,
    distance='mean exact marginal empirical W2 squared on common quantile coordinates',
    sensor_information='patch means, population stds and empirical quantiles only',
    quantiles=True, exactly_identical_to_marginal_Gaussian_W2_squared=False,
    current_Gaussian_and_background_sensor_inputs='mean/std20 subset of permitted distribution coordinates',
    Gaussian_condition_sensor_inputs='past empirical distributions via distribution encoder',
)


class DistributionEmbedding(nn.Module):
    def __init__(self, hidden, prototype):
        super().__init__()
        self.quantile_width=CommonQuantileCoordinates(moment.PATCH_SIZE).feature_dim
        self.input_dim=2+self.quantile_width
        self.projection=nn.Linear(self.input_dim, hidden, device=prototype.device, dtype=prototype.dtype)

    def encode(self, values, valid):
        if values.ndim!=4 or values.shape[-1]!=self.input_dim:
            raise ValueError('W2 accepts only precomputed moment/quantile distribution coordinates')
        means=values[..., 0].transpose(1, 2)
        scales=values[..., 1].transpose(1, 2)
        quantiles=values[..., 2:].permute(0, 2, 1, 3).flatten(2)
        inner=quantiles@quantiles.transpose(-1, -2)/values.shape[1]
        norm=quantiles.square().sum(-1)/values.shape[1]
        distance=(norm[:, :, None]+norm[:, None, :]-2*inner).clamp_min(0.)
        bundle=PatchBundle(means, scales, None, distance, None, inner, None, values, valid)
        tokens=self.projection(values)*valid[:, None, :, None].to(values.dtype)
        return tokens, bundle


class Kernel(moment.Kernel):
    VARIANT=CANONICAL_VARIANT


class DistributionBackbone(moment.MomentBackbone):
    def __init__(self, source):
        super().__init__(source)
        self.variant=CANONICAL_VARIANT
        self.patch_embedding=DistributionEmbedding(self.embedding_dim, next(source.parameters()))
        for block in self.blocks:
            block.time_attention.kernel=Kernel(block.time_attention.kernel)
        self.current_pool.kernel=Kernel(self.current_pool.kernel)


class DistributionEncoder(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.backbone=DistributionBackbone(source)

    def forward(self, values, age, valid):
        return self.backbone(values, age, age.new_zeros((*age.shape, 0)), valid, return_feature=True)[0]


def _install_distribution_encoder(model, install_seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(install_seed))
        model.base.encoder=DistributionEncoder(model.base.encoder.backbone)
    model.simple_sensor_interface='distribution_moments_quantiles_Gaussian_moment20_metadata_wash'
    model.simple_geometry_audit=dict(PROFILE, parameters=sum(p.numel() for p in model.parameters()))
    return model


def construct(relative, target_scale, variant=VARIANT, install_seed=2127, model_args=None,
              absolute_initialization=None):
    if variant!=VARIANT: raise ValueError(variant)
    model=moment.construct(relative, target_scale, 'only_d1', install_seed, model_args,
                           absolute_initialization=absolute_initialization)
    return _install_distribution_encoder(model, install_seed+1)


def settings(variant=VARIANT, fold=1, device='cuda:0'):
    if variant!=VARIANT: raise ValueError(variant)
    args=moment.settings('only_d1', fold, device)
    args.geometry_variant=VARIANT
    return args


def setup(frame, washes, split, args):
    model, scaler, initialization, relative, audit=moment.setup(frame, washes, split, args)
    model=_install_distribution_encoder(model, args.seed+102)
    audit.update(PROFILE); audit['parameters']=sum(p.numel() for p in model.parameters())
    return model, scaler, initialization, relative, audit


def series_for(variant, frame, washes, scaler, device):
    if variant!=VARIANT: raise ValueError(variant)
    return moment.series_for('only_d1', frame, washes, scaler, device)


def prepare_batch(raw, current=None, previous=None):
    out=moment.prepare_batch(raw, current, previous)
    sequence=raw['sequence']; valid=raw['valid'].bool()
    b,t,v,w=sequence.shape
    values=sequence.reshape(b*t,v,w).unfold(-1,moment.PATCH_SIZE,moment.STRIDE)
    mask=valid.reshape(b*t,w).unfold(-1,moment.PATCH_SIZE,moment.STRIDE)[:,None]
    quantiles=CommonQuantileCoordinates(moment.PATCH_SIZE).to(sequence.device)(values,mask)
    quantiles=quantiles.reshape(b,t,v,quantiles.shape[-2],quantiles.shape[-1])
    out['sequence_statistics']=torch.cat([out['sequence_statistics'],quantiles],-1)
    return out


def batch_chunk(series, engines, offset, chunk, window):
    raw=moment.source_data.batch_chunk(series, engines, offset, chunk, window)
    current=raw['x'].new_zeros((*raw['active'].shape,20)); previous=[]
    for row,engine in enumerate(engines):
        item=series[engine];size=min(chunk,len(item.frame)-offset)
        if size>0:current[row,:size]=item.values['moment_x'][offset:offset+size]
        previous.append(item.values['moment_x'][max(0,min(offset-1,len(item.frame)-1))])
    return prepare_batch(raw,current,torch.stack(previous))
