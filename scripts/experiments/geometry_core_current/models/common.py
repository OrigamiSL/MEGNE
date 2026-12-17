"""Shared patch preparation and installation; no observation/filter replacement."""
from __future__ import annotations
import copy,hashlib,importlib,math
from dataclasses import dataclass
import torch
from torch import nn
from magne.ablations.structural.features import (
    CommonQuantileCoordinates,patch_values,standardized_patch_values,
)

VARIANTS=('euclidean','manhattan','cosine','wasserstein2','volterra2','only_d1','only_d2','only_d3')
CONTENT=('euclidean','manhattan','cosine','volterra2','only_d3')
EPSILON=1e-5 # The accepted GDNN patch-scale regularizer.


@dataclass
class PatchBundle:
    mean:torch.Tensor|None
    sigma:torch.Tensor|None
    descriptor:torch.Tensor|None
    moment_distance:torch.Tensor|None
    sigma_inner:torch.Tensor|None
    quantile_inner:torch.Tensor|None
    centered_quantiles:torch.Tensor|None
    features:torch.Tensor
    valid:torch.Tensor


class ProfilePatchEmbedding(nn.Module):
    """Each profile's Value/residual tokens use only its declared patch input."""
    def __init__(self,variant,patch_size,stride,hidden,prototype):
        super().__init__()
        self.variant,self.patch_size,self.stride=variant,int(patch_size),int(stride)
        self.quantiles=CommonQuantileCoordinates(patch_size)if variant in ('wasserstein2','only_d2')else None
        width=2 if variant=='only_d1'else self.quantiles.feature_dim if self.quantiles is not None else patch_size
        self.projection=nn.Linear(width,hidden,device=prototype.device,dtype=prototype.dtype)
        self.input_dim=width;self.valid=None

    def encode(self,sequence,valid):
        if sequence.ndim!=3 or valid.shape!=(sequence.shape[0],sequence.shape[-1]):
            raise ValueError('Expected sequence[B,V,T], valid[B,T]')
        if self.variant in ('euclidean','manhattan','cosine','volterra2'):
            with torch.autocast(device_type=sequence.device.type,enabled=False):
                features,_=standardized_patch_values(sequence,valid,self.patch_size,self.stride)
                mask=valid.bool().unfold(-1,self.patch_size,self.stride)[:,None]
                bundle=PatchBundle(None,None,None,None,None,None,None,features,mask[:,0].any(-1))
                # These profiles have no raw-statistic or quantile geometry.
                # The statistics required by local standardization stay inside
                # that transform and are never exposed to a learned side path.
            tokens=self.projection(features)
            return tokens*bundle.valid[:,None,:,None].to(tokens.dtype),bundle
        with torch.autocast(device_type=sequence.device.type,enabled=False):
            values,mask=patch_values(sequence,valid,self.patch_size,self.stride)
            weights=mask.to(values.dtype);present=mask.any(-1)
            count=weights.sum(-1).clamp_min(1.)
            clean=torch.where(mask,values,torch.zeros_like(values))
            mu=clean.sum(-1)/count
            centered=torch.where(mask,values-mu[...,None],torch.zeros_like(values))
            variance=centered.square().sum(-1)/count
            sigma=(variance+EPSILON).sqrt()*present
            mu=mu*present
            q=None;Q=None
            if self.quantiles is not None:
                raw_quantiles=self.quantiles(values,mask)
                q=raw_quantiles-mu[...,None]*self.quantiles.sqrt_widths.to(values.dtype)
                q=q*present[...,None]
                flat=q.permute(0,2,1,3).flatten(2)
                is_present=present[:,0]
                Q=flat@flat.transpose(-1,-2)/sequence.shape[1]
                Q=Q+EPSILON*(is_present[:,:,None]&is_present[:,None,:])
            if self.variant=='wasserstein2':
                features=raw_quantiles
            elif self.variant=='only_d1':
                features=torch.stack([mu,sigma],-1)
            else:
                standardized,_=standardized_patch_values(sequence,valid,self.patch_size,self.stride)
                features=self.quantiles(standardized,mask)if self.variant=='only_d2'else standardized
            means,scales=mu.transpose(1,2),sigma.transpose(1,2)
            moment=(((means[:,:,None]-means[:,None,:]).square()+
                     (scales[:,:,None]-scales[:,None,:]).square()).mean(-1)
                    if self.variant in ('wasserstein2','only_d1')else None)
            S=(scales@scales.transpose(-1,-2)/sequence.shape[1]
               if self.variant in ('wasserstein2','only_d2','only_d3')else None)
            descriptor=(torch.cat([means,scales],-1)/math.sqrt(2*sequence.shape[1])
                        if self.variant in ('only_d2','only_d3')else None)
            bundle=PatchBundle(means,scales,descriptor,moment,S,Q,q,features,present[:,0])
        tokens=self.projection(features)
        tokens=tokens*bundle.valid[:,None,:,None].to(tokens.dtype)
        return tokens,bundle

    def forward(self,values):
        if self.valid is None:raise ValueError('Patch validity was not supplied')
        tokens,_=self.encode(values[:,0],self.valid)
        return tokens.permute(0,3,1,2)


def select_query(value,query_index):
    if query_index is None:return value
    rows=torch.arange(value.shape[0],device=value.device)
    return value[rows,:,:,query_index][:,:,:,None,:]


def patch_pairs(value,query_index):
    if query_index is not None:
        rows=torch.arange(value.shape[0],device=value.device)
        value=value[rows,query_index][:,None,:]
    return value[:,None,None]


class KernelBase(nn.Module):
    def __init__(self,original):
        super().__init__();self.heads=original.heads;self.head_dim=original.head_dim;self.beta=float(original.beta)

    def finish(self,distance,diagnostics,**extra):
        score=-self.beta*distance.clamp_min(0.)
        return (score,dict(distance=distance,variant=self.VARIANT,**extra))if diagnostics else score


class ContentGeometry(KernelBase):
    DISTANCE=None
    def __init__(self,original):
        super().__init__(original);self.content=copy.deepcopy(original.content)

    def forward(self,tokens,ages,valid,patches=None,query_index=None,diagnostics=False):
        b,v,p,_=tokens.shape
        projected=self.content(tokens).reshape(b,v,p,self.heads,self.head_dim)
        with torch.autocast(device_type=tokens.device.type,enabled=False):
            dtype=torch.float64 if tokens.dtype==torch.float64 else torch.float32
            c=projected.to(dtype).permute(0,1,3,2,4)/self.head_dim**.25
            distance=self.DISTANCE(select_query(c,query_index),c)
        return self.finish(distance,diagnostics,content=c)


class JointGeometry(KernelBase):
    """The accepted conditional coordinate r and N, without unnecessary Q work."""
    def __init__(self,original):
        super().__init__(original)
        self.rank=original.rank
        self.content=copy.deepcopy(original.content)
        self.statistics=copy.deepcopy(original.statistics)
        self.age=copy.deepcopy(original.age)
        self.cross_gate=nn.Parameter(original.cross_gate.detach().clone())

    def coordinates(self,tokens,ages,patches,query_index):
        b,v,p,_=tokens.shape
        content=self.content(tokens).reshape(b,v,p,self.heads,self.head_dim)
        stat=self.statistics(patches.descriptor).reshape(b,p,self.heads,self.rank)
        time=self.age(ages[...,None]).reshape(b,p,self.heads,self.rank)
        dtype=patches.mean.dtype
        c=content.to(dtype).permute(0,1,3,2,4)/self.head_dim**.25
        joint=stat.to(dtype)+torch.tanh(self.cross_gate.to(dtype))[None,None,:,None]*time.to(dtype)
        joint=joint.permute(0,2,1,3)[:,None].expand(-1,v,-1,-1,-1)
        r=torch.cat([c,joint],-1);norm=(1+r.square().sum(-1)).sqrt()
        rq=select_query(r,query_index)
        nq=norm if query_index is None else norm[torch.arange(b,device=tokens.device),:,:,query_index][:,:,:,None]
        return r,norm,rq,nq


class CoreBackbone(nn.Module):
    def __init__(self,source,variant,kernel):
        super().__init__();self.variant=variant
        for n in ('embedding_dim','num_sensors','num_variables','temporal_patch_size','temporal_patch_stride','exposure_dim','readout','output_mode'):
            setattr(self,n,getattr(source,n))
        if self.exposure_dim or self.readout!='current':raise ValueError('Expected current-readout exposure0 final GDNN')
        self.patch_embedding=ProfilePatchEmbedding(variant,self.temporal_patch_size,
            self.temporal_patch_stride,self.embedding_dim,next(source.parameters()))
        self.blocks=copy.deepcopy(source.blocks)
        for block,old in zip(self.blocks,source.blocks):block.time_attention.kernel=kernel(old.time_attention.kernel)
        self.current_pool=copy.deepcopy(source.current_pool)
        self.current_pool.kernel=kernel(source.current_pool.kernel)

    def prepare(self,sequence,valid):
        tokens,patches=self.patch_embedding.encode(sequence,valid)
        return tokens,patches,patches.valid

    def forward(self,sequence,cycle_ages,exposure,valid_cycle_mask,return_feature=False,**unused):
        if not return_feature:raise ValueError('Core replacement is an encoder')
        if exposure.shape[-1]:raise ValueError('Only exposure0 is active')
        tokens,patches,patch_valid=self.prepare(sequence,valid_cycle_mask)
        if not patch_valid.any(-1).all():raise ValueError('Every encoder input needs one nonempty patch')
        age=cycle_ages.unfold(-1,self.temporal_patch_size,self.temporal_patch_stride)
        valid=valid_cycle_mask.bool().unfold(-1,self.temporal_patch_size,self.temporal_patch_stride)
        patch_age=age.masked_fill(~valid,-1.).max(-1).values.clamp_min(0.)
        patch_exposure=exposure.new_zeros((*patch_age.shape,0))
        for block in self.blocks:tokens=block(tokens,patch_age,patch_exposure,patch_valid,patches)
        feature=self.current_pool(tokens,patch_age,patch_exposure,patch_valid,patches)
        return(feature,sequence.new_zeros(sequence.shape[0]),sequence.new_zeros((sequence.shape[0],0)),
               valid_cycle_mask.float().mean(-1))

    def describe_policy(self):
        kinds={'wasserstein2':'raw empirical quantiles','only_d1':'raw patch mean and regularized standard deviation',
               'only_d2':'population-standardized empirical quantiles'}
        return dict(variant=self.variant,scope='GDNN core representation and matching replacement',
            token_Value_residual_input=kinds.get(self.variant,'population-standardized ordered patch samples'),
            patch_input_width=self.patch_embedding.input_dim,embedding_dimension=self.embedding_dim,
            ordered_convolution_retained=False,quantile_sort_used=self.variant in ('wasserstein2','only_d2'),
            all_three_time_kernels_and_current_pool_replaced=True,
            channel_attention_FFN_residual_retained=True,causal_mask_retained=True,
            history_time_prior_retained=True,last_valid_query_readout_retained=True,
            component_names_mean_matching_contributions=True,
            outer_physical_sensor_Gaussian_and_wash_interfaces_unchanged=True)


def _digest(state):
    digest=hashlib.sha256()
    for name,t in sorted(state.items()):
        value=t.detach().cpu().contiguous();digest.update(name.encode());digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def install(model,variant,seed):
    """In place, replace only the encoder core, preserving outer tensors and RNG."""
    if variant not in VARIANTS:raise ValueError('Unknown core variant: '+str(variant))
    if not getattr(model,'use_sensor_compensation',False)or model.base.events[-1].out_features!=5:
        raise ValueError('Expected the final noQ+J20 model before core installation')
    if hasattr(model,'geometry_core_audit'):raise ValueError('Core was already installed')
    prefix='base.encoder.backbone.'
    outer={k:v.detach().clone()for k,v in model.state_dict().items()if not k.startswith(prefix)}
    ids={k:id(v)for k,v in model.named_parameters()if not k.startswith(prefix)}
    module=importlib.import_module('.'+variant,__package__)
    cuda_devices=list(range(torch.cuda.device_count()))if torch.cuda.is_initialized()else []
    with torch.random.fork_rng(devices=cuda_devices):
        # Seed only generators that already exist; CPU preflight never queues
        # a CUDA lazy-seed callback or initializes a CUDA context.
        torch.random.default_generator.manual_seed(int(seed))
        for device_index in cuda_devices:torch.cuda.default_generators[device_index].manual_seed(int(seed))
        backbone=CoreBackbone(model.base.encoder.backbone,variant,module.Kernel)
        backbone=backbone.to(device=next(model.parameters()).device)
    model.base.encoder.backbone=backbone
    after={k:v for k,v in model.state_dict().items()if not k.startswith(prefix)}
    if set(after)!=set(outer)or any(not torch.equal(v,after[k])for k,v in outer.items()):
        raise AssertionError('An outer tensor changed')
    if any(id(dict(model.named_parameters())[k])!=v for k,v in ids.items()):
        raise AssertionError('An outer Parameter object changed')
    model.geometry_core_audit=dict(family='current_noQ_J20_core_representation_v1',
        variant=variant,initialization_seed=int(seed),parameters=sum(p.numel()for p in model.parameters()),
        outer_state_sha256=_digest(outer),outer_tensor_count=len(outer),outer_parameters_identical=True,
        outer_tensors_bitwise_equal=True,constructor_CPU_RNG_isolated=True,
        constructor_initialized_CUDA_RNG_devices_preserved=cuda_devices,
        constructor_does_not_initialize_CUDA=True,
        new_patch_linear_initialization='PyTorch default at actual declared input width',
        metadata_event_J_A_r0_D_and_sensorJ20_retained=True,raw_Gaussian11_observation35_retained=True)
    model.geometry_core_audit.update(backbone.describe_policy())
    model.geometry_core_audit.update(module.PROFILE)
    return model
