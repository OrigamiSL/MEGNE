"""Whole wash/reference-observation package ablation with absolute sensors.

This is not a pure J intervention: all wash responses and the ten reference
sensor-error states are removed together. The retained GDNN and 34->35 heads
operate unchanged. The Gaussian state is the single absolute normalized margin.
"""
from __future__ import annotations
from types import MethodType
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from magne.data.access import TARGET
from magne.joint_observation.history import EngineSeries, robust_sensors
from magne.observation_stability.obs_feature_age_bounded35_model import homogeneous_lift

FORMAT='magne_no_wash_absolute_observation_v1'


def fit_absolute_observation(frame, engines, scaler):
    """FIT-only weighted x = intercept + h * absolute normalized margin.

    Each physical engine has equal total weight; all its observations share
    that weight. The residual covariance is used once, without an iid-reference
    factor one half. Sensor repair is the existing TRAIN-scaled causal repair.
    """
    xs=[];zs=[];weights=[];counts={}
    for engine,group in frame[frame.physical_engine_id.isin(engines)].groupby('physical_engine_id',sort=True):
        group=group.sort_values(['observation_datetime','installation_id'])
        x,_=robust_sensors(group,scaler)
        z=(group[TARGET].to_numpy(float)-scaler.target_center)/scaler.target_scale
        if not len(z):continue
        xs.append(x.astype(float));zs.append(z);weights.append(np.full(len(z),1./len(z)));counts[str(engine)]=len(z)
    if set(counts)!=set(map(str,engines)):raise ValueError('Every declared FIT engine must have calibration rows')
    x=np.concatenate(xs);z=np.concatenate(zs);w=np.concatenate(weights);w/=w.sum()
    design=np.column_stack([np.ones_like(z),z]);root=np.sqrt(w)
    beta,_,rank,_=np.linalg.lstsq(design*root[:,None],x*root[:,None],rcond=None)
    residual=x-design@beta
    covariance=residual.T@(w[:,None]*residual)+np.eye(10)*1e-3
    return dict(intercept=beta[0].tolist(),sensitivity=beta[1].tolist(),covariance=covariance.tolist(),
        fit_metadata=dict(engines=sorted(counts),rows_per_engine=counts,rows=len(z),design_rank=int(rank),
            equal_total_weight_per_physical_engine=True,target_coordinate='(EGTHDM-target_center)/target_scale',
            sensor_coordinate='TRAIN median/IQR; same causal robust_sensors repair',
            covariance='Full weighted residual covariance plus existing1e-3 numerical ridge; no reference-error half factor',
            fit_uses_nonFIT_engines=False))


def build_series(frame, washes, scaler, device):
    """Current sensor validity only; no wash data or first-sensor mask is read."""
    result={}
    for engine,rows in frame.groupby('physical_engine_id',sort=True):
        rows=rows.sort_values(['observation_datetime','installation_id']).reset_index(drop=True).copy()
        x,sensor_valid=robust_sensors(rows,scaler)
        rows['repaired_sensor_count']=(~sensor_valid).sum(-1)
        times=rows.observation_datetime.to_numpy(dtype='datetime64[ns]')
        days=((times-times[0])/np.timedelta64(1,'D')).astype(np.float64)
        install=rows.installation_id.to_numpy();start=np.zeros(len(rows),np.int64);current=0
        for i in range(len(rows)):
            if i and install[i]!=install[i-1]:current=i
            start[i]=current
        # Exactly one known physical-engine first margin, retained as a context
        # and initial state. No later target is used to construct an input.
        initial=(float(rows.initial_egthdm_c.iloc[0])-scaler.target_center)/scaler.target_scale
        values=dict(x=x,sensor_valid=sensor_valid,
            day=days.astype(np.float32),age=rows.days_since_install.to_numpy(np.float32)/scaler.age_scale,
            dt=np.r_[0.,np.diff(days)].astype(np.float32),start=start,
            reinstall=np.r_[0.,install[1:]!=install[:-1]].astype(np.float32),
            initial=np.full(len(rows),initial,np.float32),
            target=(rows[TARGET].to_numpy(np.float32)-scaler.target_center)/scaler.target_scale,
            known=rows.is_initial_reference.to_numpy(np.float32))
        result[str(engine)]=EngineSeries(str(engine),rows,{k:torch.as_tensor(v,device=device) for k,v in values.items()})
    return result


def batch_chunk(series, engines, offset, chunk, window):
    """Strict-past GDNN windows; no initial_x/history/event interface remains."""
    selected=[series[e] for e in engines];device=selected[0].values['x'].device;b=len(selected)
    out={}
    for key in ['day','age','dt','initial','target','known','reinstall','x','sensor_valid']:
        value=selected[0].values[key]
        out[key]=torch.zeros((b,chunk,*value.shape[1:]),dtype=value.dtype,device=device)
    out['active']=torch.zeros((b,chunk),dtype=torch.bool,device=device)
    out['sequence']=torch.zeros((b,chunk,10,window),device=device)
    out['sequence_age']=torch.zeros((b,chunk,window),device=device)
    out['valid']=torch.zeros((b,chunk,window),dtype=torch.bool,device=device)
    out['previous_x']=torch.stack([s.values['x'][max(0,min(offset-1,len(s.frame)-1))] for s in selected])
    out['length']=torch.tensor([max(len(s.frame)-1,1) for s in selected],device=device)
    position=torch.arange(window,device=device)
    for k,s in enumerate(selected):
        size=min(chunk,len(s.frame)-offset)
        if size<=0:continue
        index=torch.arange(offset,offset+size,device=device)
        for key in ['day','age','dt','initial','target','known','reinstall','x','sensor_valid']:
            out[key][k,:size]=s.values[key][index]
        out['active'][k,:size]=True
        indices=index[:,None]-window+position[None]
        valid=(indices>=s.values['start'][index,None])&(indices<index[:,None]);safe=indices.clamp_min(0)
        out['sequence'][k,:size]=(s.values['x'][safe]*valid[:,:,None]).transpose(1,2)
        out['sequence_age'][k,:size]=s.values['age'][safe]*valid
        out['valid'][k,:size]=valid
    return out


def absolute_observation_parameters(self,batch,amp=False):
    b,t=batch['active'].shape
    sequence=batch['sequence'].reshape(-1,10,batch['sequence'].shape[-1])
    age=batch['sequence_age'].reshape(-1,batch['sequence_age'].shape[-1]);valid=batch['valid'].reshape_as(age)
    nonempty=batch['active'].reshape(-1)&valid.any(-1)
    feature=sequence.new_zeros((b*t,self.hidden_dim))
    with torch.autocast(device_type=sequence.device.type,dtype=torch.bfloat16,enabled=amp):
        if bool(nonempty.any()):feature[nonempty]=self.encoder(sequence[nonempty],age[nonempty],valid[nonempty]).float()
    feature=feature.reshape(b,t,-1)
    previous=torch.cat([batch['previous_x'][:,None],batch['x'][:,:-1]],1)
    context=homogeneous_lift(torch.cat([feature,batch['initial'][...,None],batch['age'][...,None]],-1))
    offset=self.offset(context);h=self.sensitivity[None,None]+self.sensitivity_delta(context)
    scale=F.softplus(self.noise_scale(context).squeeze(-1))+1e-4
    indices=self.covariance_indices
    raw=self.covariance_raw.new_zeros((10,10)).index_put((indices[0],indices[1]),self.covariance_raw)
    lower=torch.tril(raw,diagonal=-1)+torch.diag(F.softplus(raw.diagonal())+1e-4)
    base_cov=lower@lower.T+torch.eye(10,device=raw.device)*1e-5
    covariance=scale[...,None,None]*base_cov[None,None]
    mask=batch['sensor_valid'].to(h.dtype)
    covariance=covariance*mask[..., :,None]*mask[...,None,:]+torch.diag_embed(1.-mask)
    observation=h[...,None]*mask[...,None]
    y=(batch['x']-offset)*mask
    return y,observation,covariance,base_cov,None,previous


def absolute_observation_loss(self,batch,amp=False):
    y,h,noise,_,_,_=self.observation_parameters(batch,amp)
    residual=y-h[...,0]*batch['target'][...,None]
    chol=torch.linalg.cholesky(noise)
    whitened=torch.linalg.solve_triangular(chol,residual[...,None],upper=False).squeeze(-1)
    return .5*(whitened.square().sum(-1)+2*torch.log(chol.diagonal(dim1=-2,dim2=-1)).sum(-1))/10.


@torch.jit.script
def scan_absolute(y:torch.Tensor,observation:torch.Tensor,noise:torch.Tensor,
                  drift:torch.Tensor,process:torch.Tensor,reinstall_variance:torch.Tensor,
                  dt:torch.Tensor,known:torch.Tensor,active:torch.Tensor,
                  mean:torch.Tensor,covariance:torch.Tensor):
    """Scalar Joseph recursion with no zero-width memory inside its graph."""
    predictions=torch.jit.annotate(list[torch.Tensor],[])
    variances=torch.jit.annotate(list[torch.Tensor],[])
    gains=torch.jit.annotate(list[torch.Tensor],[])
    m=mean[:,0];p=covariance[:,0,0]
    for i in range(y.size(1)):
        prior=m+drift[:,i]*dt[:,i]
        prior_p=p+process[:,i]*dt[:,i]+reinstall_variance[:,i]
        h=observation[:,i,:,0];R=noise[:,i]
        ph=prior_p[:,None]*h
        chol=torch.linalg.cholesky(R+h[:,:,None]*ph[:,None,:])
        k=torch.cholesky_solve(ph[...,None],chol).squeeze(-1)
        posterior=prior+(k*(y[:,i]-h*prior[:,None])).sum(-1)
        a=1.-(k*h).sum(-1)
        noise_variance=torch.matmul(k[:,None,:],torch.matmul(R,k[:,:,None])).reshape(-1)
        posterior_p=a.square()*prior_p+noise_variance
        use=active[:,i]&(known[:,i]<.5)
        m=torch.where(use,posterior,m);p=torch.where(use,posterior_p,p)
        predictions.append(m);variances.append(p)
        reduction=(prior_p-posterior_p)/prior_p.clamp_min(1e-12)
        gains.append(torch.where(use,reduction,torch.zeros_like(reduction)))
    return (torch.stack(predictions,1),torch.stack(variances,1),torch.stack(gains,1),
            m[:,None],p[:,None,None])


class AbsoluteNoWashFilter(nn.Module):
    """One absolute-margin state, Joseph covariance, actual elapsed times."""
    def __init__(self,base):
        super().__init__();self.base=base

    def observation_loss(self,batch,amp=False):return self.base.observation_loss(batch,amp)

    def forward(self,batch,state=None,amp=False):
        base=self.base;y,h,noise,_,_,previous=base.observation_parameters(batch,amp)
        condition=base.process_condition(previous,batch['initial'])
        drift=base.drift(condition).squeeze(-1)/base.target_scale
        process=(F.softplus(base.process(condition).squeeze(-1))+.001)/base.target_scale**2
        install=batch['reinstall']*F.softplus(base.install_variance_raw)/base.target_scale**2
        if state is None:
            mean=batch['initial'][:,0,None].clone();covariance=y.new_zeros((len(mean),1,1));empty=y.new_zeros((len(mean),0))
        else:mean,covariance,empty=state
        if mean.shape!=(y.size(0),1) or covariance.shape!=(y.size(0),1,1) or empty.shape!=(y.size(0),0):
            raise ValueError('Expected one absolute margin coordinate and no reference/wash coordinates')
        # The scalar Gaussian recursion has no memory operations. Its empty
        # compatibility state is carried outside the differentiable JIT graph.
        output=scan_absolute(y,h,noise,drift,process,install,batch['dt'],
            batch['known'],batch['active'],mean,covariance)
        numerator=torch.cholesky_solve(h,torch.linalg.cholesky(noise))
        information=(h[...,0]*numerator[...,0]).sum(-1)
        measurement=(y*numerator[...,0]).sum(-1)/information.clamp_min(1e-8)
        measurement=torch.where(information>1e-8,measurement,batch['initial'])
        return output[:3],(output[3],output[4],empty),measurement


def install(model_noQ,absolute_initialization):
    """Transfer a fresh age35/noQ base before any J-difference head is added.

    All GDNN/control/35D head Parameter objects are preserved. Only the absolute
    calibration tensors and offset bias are filled from FIT data.
    """
    base=model_noQ.base
    if base.hidden_dim!=32 or base.offset.in_features!=35:raise ValueError('Expected the retained age35 base')
    for name in ['offset','sensitivity_delta','noise_scale']:
        if bool(torch.count_nonzero(getattr(base,name).weight)):raise ValueError('Install only on fresh zero observation heads')
    kept={name:id(value) for name,value in base.named_parameters() if not name.startswith(('events.','initial_recovery.'))}
    with torch.no_grad():
        base.sensitivity.copy_(torch.as_tensor(absolute_initialization['sensitivity'],device=base.sensitivity.device,dtype=base.sensitivity.dtype))
        base.offset.bias.copy_(torch.as_tensor(absolute_initialization['intercept'],device=base.offset.bias.device,dtype=base.offset.bias.dtype))
        covariance=torch.as_tensor(absolute_initialization['covariance'],device=base.covariance_raw.device,dtype=base.covariance_raw.dtype)
        # Invert the unchanged positive-Cholesky parameterization, including
        # its numerical diagonal floors, to initialize the fitted base R.
        chol=torch.linalg.cholesky(covariance-torch.eye(10,device=covariance.device)*1e-5)
        positive=chol.diagonal()-1e-4
        if not bool((positive>0).all()):raise ValueError('Fitted covariance is below the retained numerical floor')
        inverse=positive+torch.log(-torch.expm1(-positive))
        raw=torch.tril(chol,diagonal=-1)+torch.diag(inverse)
        indices=base.covariance_indices;base.covariance_raw.copy_(raw[indices[0],indices[1]])
    for name in ['events','initial_recovery','rate_raw']:
        if hasattr(base,name):delattr(base,name)
    if hasattr(model_noQ,'memory'):delattr(model_noQ,'memory')
    base.modes=0
    base.observation_parameters=MethodType(absolute_observation_parameters,base)
    base.observation_loss=MethodType(absolute_observation_loss,base)
    result=AbsoluteNoWashFilter(base)
    if any(id(value)!=kept[name] for name,value in base.named_parameters()):raise AssertionError('A retained Parameter object changed')
    count=sum(p.numel() for p in result.parameters())
    if count!=49576:raise ValueError(f'Unexpected absolute package ablation size {count}; install before adding a J-difference head')
    result.absolute_ablation_metadata=dict(format=FORMAT,parameters=count,Gaussian_state_dimension=1,
        target_coordinate='absolute normalized margin',output='absolute normalized margin; no extra m0 addition',
        GDNN_unchanged=True,observation_condition_dimension=35,control_input_dimension=11,
        sensor_reference_difference=False,reference_sensor_mask=False,reference_error_state_dimension=0,
        wash_network=False,initial_recovery=False,finite_wash_memory=False,J_difference_head=False,
        current_sensor_validity_only=True,initial_covariance=0,known_first_margin_initial_state=True,
        reinstall_variance_retained=True,observation_covariance='absolute residual R, no iid reference half factor',
        same_retained_parameter_objects=True,
        dedicated_scalar_scripted_scan=True,zero_width_operations_inside_scan=False,
        interpretation='Whole water/reference-observation branch package ablation, not a pure causal J intervention')
    return result


def build_model(initialization,target_scale,device='cpu',**model_args):
    """Checkpoint reconstruction; runner scratch training should use install()."""
    from magne.joint_observation.factory import build_model as relative_build
    from magne.observation_stability.obs_feature_age_bounded35_model import install as install_age35
    args=dict(model_args);args['modes']=4
    relative=relative_build(initialization,target_scale,device=device,**args)
    return install(install_age35(relative),initialization).to(device)
