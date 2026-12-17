"""Native five-member physical-mean feedback with private filter states.

The factory's transformed batch is the sole input. No raw sensor batch is
rebuilt. Relative reference-error Gaussian, absolute Gaussian, no-wash scalar
Gaussian, and sensor-free deterministic process recursions keep their native
coordinate conventions. Only the physical margin mean is shared after each
active unknown observation; covariance, nuisance coordinates and response
memory remain private. This is an equal-weight recurrent ensemble, not a joint
Bayesian posterior or an estimate of ensemble uncertainty.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from magne.joint_observation.training import groups_for

SEEDS = (2026, 2027, 2028, 2029, 2030)
KEY = ['physical_engine_id', 'installation_id', 'observation_datetime', 'observation_index']


@dataclass
class PreparedMember:
    parts: tuple
    kind: int  # 0 Gaussian+memory; 1 scalar Gaussian without wash; 2 process only
    native_state_arity: int
    measurement: Any


@torch.no_grad()
def precompute_member(model, batch, state=None, amp=False):
    """Reproduce native forward before its scan, using no target-label field.

    Sixteen tensor fields follow magne.joint_observation.filter.scan. Process
    only uses zero-size observation/covariance placeholders outside the scan;
    the scripted loop has an explicit branch that never performs conditioning.
    """
    base = model.base
    if not hasattr(base, 'observation_parameters'):
        if not hasattr(base, 'drift_rate') or not hasattr(model, 'memory'):
            raise ValueError('Unsupported sensor-free native forward')
        initial = batch['initial']
        drift = base.drift_rate(initial)
        immediate, amplitude = base.event_terms(batch)
        delayed = (model.memory.transition(batch['event_age'])@amplitude[..., None]).squeeze(-1)
        mask = batch['event_mask']
        jump = ((immediate+(amplitude-delayed).sum(-1))*mask).sum(-1)
        injection = (delayed*mask[..., None]).sum(-2)
        transition = model.memory.transition(batch['dt'])
        if state is None:
            mean, recovery = initial.new_zeros(initial.size(0)), base.initial_memory(batch)
        else:
            mean, recovery = state
        b, t = initial.shape
        y = initial.new_zeros((b,t,0)); h = initial.new_zeros((b,t,0,1))
        noise = initial.new_zeros((b,t,0,0))
        process = jump_var = initial.new_zeros((b,t))
        covariance = initial.new_zeros((b,1,1))
        return PreparedMember((y,h,noise,drift,process,jump,injection,jump_var,batch['dt'],
            transition,initial,batch['known'],batch['active'],mean[:,None],covariance,recovery),2,2,None)

    y, h, noise, base_cov, _, previous = base.observation_parameters(batch, amp)
    condition = base.process_condition(previous, batch['initial'])
    drift = base.drift(condition).squeeze(-1)/base.target_scale
    process = (F.softplus(base.process(condition).squeeze(-1))+.001)/base.target_scale**2
    relative = h.size(-1) != 1
    if relative and h.size(-1) != h.size(-2)+1:
        raise ValueError('Relative Gaussian state does not match native reference-error coordinates')
    if hasattr(model, 'memory'):
        immediate, variance, amplitude = base.event_terms(batch)
        delayed = (model.memory.transition(batch['event_age'])@amplitude[...,None]).squeeze(-1)
        mask = batch['event_mask']
        jump = ((immediate+(amplitude-delayed).sum(-1))*mask).sum(-1)
        if getattr(model, 'use_sensor_compensation', False):
            if not relative or not hasattr(model, 'sensor_compensation'):
                raise ValueError('Sensor compensation is declared without its native relative path')
            gate = (mask.sum(-1)>0)&batch['active']&(batch['known']<.5)
            jump = jump+torch.where(gate,model.sensor_compensation(batch),torch.zeros_like(jump))
        injection = (delayed*mask[...,None]).sum(-2)
        jump_var = (variance*mask).sum(-1)+batch['reinstall']*F.softplus(base.install_variance_raw)/base.target_scale**2
        if state is None:
            b = y.size(0)
            if relative:
                n, v = h.size(-1), base_cov.size(-1)
                mean = y.new_zeros((b,n))
                upper = y.new_zeros((b,1,n))
                lower = torch.cat([y.new_zeros((b,v,1)),base_cov[None].expand(b,-1,-1)],-1)
                state = mean,torch.cat([upper,lower],-2),base.initial_memory(batch)
            else:
                mean = batch['initial'][:,0,None].clone()
                state = mean,y.new_zeros((len(mean),1,1)),base.initial_memory(batch)
        scan_initial = batch['initial'] if relative else torch.zeros_like(batch['initial'])
        transition = model.memory.transition(batch['dt'])
        kind = 0
    else:
        if relative:
            raise ValueError('Unknown relative no-memory forward; explicit native adapter required')
        if state is None:
            mean = batch['initial'][:,0,None].clone()
            state = mean,y.new_zeros((len(mean),1,1)),y.new_zeros((len(mean),0))
        b,t = batch['active'].shape
        jump = y.new_zeros((b,t)); injection = y.new_zeros((b,t,0))
        jump_var = batch['reinstall']*F.softplus(base.install_variance_raw)/base.target_scale**2
        transition = y.new_zeros((b,t,0,0))
        scan_initial = torch.zeros_like(batch['initial'])
        kind = 1
    numerator = torch.cholesky_solve(h[...,:1],torch.linalg.cholesky(noise))
    information = (h[...,0]*numerator[...,0]).sum(-1)
    measurement = (y*numerator[...,0]).sum(-1)/information.clamp_min(1e-8)
    if relative:
        measurement = batch['initial']+measurement
    else:
        measurement = torch.where(information>1e-8,measurement,batch['initial'])
    return PreparedMember((y,h,noise,drift,process,jump,injection,jump_var,batch['dt'],
        transition,scan_initial,batch['known'],batch['active'],*state),kind,3,measurement)


@torch.jit.script
def synchronized_scan(y:torch.Tensor, observation:torch.Tensor, noise:torch.Tensor,
        drift:torch.Tensor, process:torch.Tensor, jump:torch.Tensor, injection:torch.Tensor,
        jump_var:torch.Tensor, dt:torch.Tensor, transition:torch.Tensor, initial:torch.Tensor,
        known:torch.Tensor, active:torch.Tensor, mean:torch.Tensor, covariance:torch.Tensor,
        recovery:torch.Tensor, scales:torch.Tensor, centers:torch.Tensor, kind:int,
        feedback:bool=True):
    predictions=torch.jit.annotate(list[torch.Tensor],[])
    variances=torch.jit.annotate(list[torch.Tensor],[])
    gains=torch.jit.annotate(list[torch.Tensor],[])
    physical_means=torch.jit.annotate(list[torch.Tensor],[])
    member_physical=torch.jit.annotate(list[torch.Tensor],[])
    eye=torch.eye(mean.size(-1),dtype=mean.dtype,device=mean.device)[None,None]
    for i in range(initial.size(2)):
        use=active[:,:,i]&(known[:,:,i]<.5)
        if kind==1:
            # Native scan_absolute arithmetic, including Joseph scalar form.
            m=mean[...,0];p=covariance[...,0,0]
            prior=m+drift[:,:,i]*dt[:,:,i]
            prior_p=p+process[:,:,i]*dt[:,:,i]+jump_var[:,:,i]
            h=observation[:,:,i,:,0];R=noise[:,:,i]
            ph=prior_p[...,None]*h
            chol=torch.linalg.cholesky(R+h[:,:,:,None]*ph[:,:,None,:])
            k=torch.cholesky_solve(ph[...,None],chol).squeeze(-1)
            posterior=prior+(k*(y[:,:,i]-h*prior[...,None])).sum(-1)
            a=1.-(k*h).sum(-1)
            nv=torch.matmul(k[:,:,None,:],torch.matmul(R,k[:,:,:,None])).squeeze(-1).squeeze(-1)
            posterior_p=a.square()*prior_p+nv
            mean=torch.where(use,posterior,m)[...,None]
            covariance=torch.where(use,posterior_p,p)[...,None,None]
            reduction=(prior_p-posterior_p)/prior_p.clamp_min(1e-12)
            gain=torch.where(use,reduction,torch.zeros_like(reduction))
        elif kind==2:
            advanced=torch.matmul(transition[:,:,i],recovery[...,None]).squeeze(-1)
            change=drift[:,:,i]*dt[:,:,i]
            change=change+(recovery-advanced).sum(-1)+jump[:,:,i]
            prior=mean[...,0]+change
            mean=torch.where(use,prior,mean[...,0])[...,None]
            recovery=torch.where(active[:,:,i,None],advanced+injection[:,:,i],recovery)
            gain=torch.zeros_like(prior)
        else:
            advanced=torch.matmul(transition[:,:,i],recovery[...,None]).squeeze(-1)
            change=drift[:,:,i]*dt[:,:,i]+(recovery-advanced).sum(-1)+jump[:,:,i]
            prior=mean+torch.cat([change[...,None],torch.zeros_like(mean[...,1:])],-1)
            q=process[:,:,i]*dt[:,:,i]+jump_var[:,:,i]
            qv=torch.cat([q[...,None],torch.zeros_like(mean[...,1:])],-1)
            p=covariance+torch.diag_embed(qv)
            h=observation[:,:,i]
            ph=torch.matmul(p,h.transpose(-1,-2))
            chol=torch.linalg.cholesky(torch.matmul(h,ph)+noise[:,:,i])
            k=torch.cholesky_solve(ph.transpose(-1,-2),chol).transpose(-1,-2)
            innovation=y[:,:,i]-torch.matmul(h,prior[...,None]).squeeze(-1)
            updated=prior+torch.matmul(k,innovation[...,None]).squeeze(-1)
            a=eye-torch.matmul(k,h)
            updated_p=a@p@a.transpose(-1,-2)+k@noise[:,:,i]@k.transpose(-1,-2)
            updated_p=.5*(updated_p+updated_p.transpose(-1,-2))
            mean=torch.where(use[...,None],updated,mean)
            covariance=torch.where(use[...,None,None],updated_p,covariance)
            recovery=torch.where(active[:,:,i,None],advanced+injection[:,:,i],recovery)
            reduction=(p[...,0,0]-updated_p[...,0,0])/p[...,0,0].clamp_min(1e-12)
            gain=torch.where(use,reduction,torch.zeros_like(reduction))
        prediction=initial[:,:,i]+mean[...,0]
        physical=prediction.double()*scales[:,None]+centers[:,None]
        shared=physical.mean(0)
        predictions.append(prediction);variances.append(covariance[...,0,0]);gains.append(gain)
        member_physical.append(physical);physical_means.append(shared)
        if feedback and initial.size(0)>1:
            # Absolute scan_initial=0; relative scan_initial=(m0-center)/scale.
            replacement=((shared[None]-centers[:,None])/scales[:,None]-initial[:,:,i].double()).to(mean.dtype)
            margin=torch.where(use,replacement,mean[...,0])
            mean=torch.cat([margin[...,None],mean[...,1:]],-1)
    return (torch.stack(physical_means,1),torch.stack(predictions,2),torch.stack(variances,2),
        torch.stack(gains,2),torch.stack(member_physical,2),mean,covariance,recovery)


@torch.no_grad()
def consensus_chunk(models,batches,scalers,reference_m0_c=None,state=None,amp=False,feedback=True):
    """Native one/five-member chunk; training labels are always poisoned.

    Native state tuple lengths are preserved, including noGDNN's two entries.
    One member is allowed solely for exact native-interface selfchecks.
    """
    count=len(models)
    if count not in (1,5) or len(batches)!=count or len(scalers)!=count:
        raise ValueError('Expected a native selfcheck member or all five fixed ensemble members')
    if state is not None and len(state)!=count:raise ValueError('Need one private state per member')
    axes=('active','known','dt')
    if any(not torch.equal(batches[0][name],b[name])for b in batches[1:]for name in axes):
        raise ValueError('Ensemble members differ in physical observation/time axes')
    device=batches[0]['initial'].device
    scales=torch.tensor([s.target_scale for s in scalers],device=device,dtype=torch.float64)
    centers=torch.tensor([s.target_center for s in scalers],device=device,dtype=torch.float64)
    if not bool(torch.isfinite(scales).all()&(scales>0).all()&torch.isfinite(centers).all()):
        raise ValueError('Invalid saved target units')
    if reference_m0_c is not None:
        m0=torch.as_tensor(reference_m0_c,device=device,dtype=torch.float64)
        if m0.shape!=batches[0]['active'].shape[:1]:raise ValueError('Wrong physical anchor shape')
        for j,batch in enumerate(batches):
            decoded=batch['initial'].double()*scales[j]+centers[j]
            tolerance=16*torch.finfo(batch['initial'].dtype).eps*(1+m0.abs()+scales[j])
            if bool((batch['active']&((decoded-m0[:,None]).abs()>tolerance[:,None])).any()):
                raise ValueError('A member uses a different known physical initial margin')
    prepared=[]
    for j,(model,batch)in enumerate(zip(models,batches)):
        model.eval()
        own=dict(batch)
        if 'target'in own:own['target']=torch.full_like(own['target'],float('nan'))
        prepared.append(precompute_member(model,own,None if state is None else state[j],
            amp[j]if isinstance(amp,(tuple,list))else amp))
    kinds={item.kind for item in prepared}
    if len(kinds)!=1:raise ValueError('A five-seed ensemble must share one native model family')
    shapes=[tuple(value.shape)for value in prepared[0].parts]
    if any([tuple(value.shape)for value in p.parts]!=shapes for p in prepared[1:]):
        raise ValueError('The five members have different state/observation/memory widths')
    stacked=[torch.stack([part.parts[j]for part in prepared])for j in range(16)]
    result=synchronized_scan(*stacked,scales,centers,prepared[0].kind,feedback)
    native_states=[]
    for j,item in enumerate(prepared):
        native_states.append((result[5][j,:,0],result[7][j])if item.native_state_arity==2
            else(result[5][j],result[6][j],result[7][j]))
    measurements=(result[1]if prepared[0].kind==2 else torch.stack([p.measurement for p in prepared]))
    return dict(physical_mean=result[0],member_normalized_predictions=result[1],
        member_normalized_variances=result[2],member_gains=result[3],member_physical_predictions=result[4],
        member_physical_variances=result[2].double()*scales[:,None,None].square(),
        member_normalized_measurements=measurements,state=native_states,
        scan_kind=prepared[0].kind,feedback=bool(feedback),member_weights=[1./count]*count)


@torch.no_grad()
def ensemble_pass(models,scalers,saved,frame,washes,expected,device,*,spec,feedback=True,
                  engine_batch=8,chunk=64,window=200):
    """Full factory-native pass, returning physical predictions at scored points.

    ``saved`` must be ordered seed2026..2030. Factory spec is mandatory, so no
    production raw-input batch function can accidentally replace a variant's
    moment/quantile/native-method information boundary.
    """
    if len(models)!=5 or len(saved)!=5 or len(scalers)!=5:
        raise ValueError('All five prescribed members are required')
    if [int(item['seed'])for item in saved]!=list(SEEDS):
        raise ValueError('Prescribed seeds must occur exactly once in order2026..2030')
    if spec is None:raise ValueError('A factory-native spec is required')
    for model,item in zip(models,saved):
        model.eval()
        if hasattr(spec,'audit'):spec.audit(model)
    series=[spec.series_for(frame,washes,scaler,torch.device(device))for scaler in scalers]
    engines=sorted(series[0]);pieces={e:[]for e in engines};candidates=[{e:[]for e in engines}for _ in models]
    for engine in engines:
        if any(not s[engine].frame[KEY].equals(series[0][engine].frame[KEY])for s in series[1:]):
            raise ValueError('Five member observation streams differ')
    amps=[bool(item['inference_settings']['amp'])for item in saved]
    for group in groups_for(series[0],engines,engine_batch):
        state=None
        maximum=max(len(series[0][e].frame)for e in group)
        m0=torch.tensor([float(series[0][e].frame.initial_egthdm_c.iloc[0])for e in group],
            device=device,dtype=torch.float64)
        for offset in range(0,maximum,chunk):
            batches=[spec.batch_chunk(s,group,offset,chunk,window)for s in series]
            result=consensus_chunk(models,batches,scalers,m0,state,amps,feedback)
            state=result['state']
            for k,engine in enumerate(group):
                size=min(chunk,len(series[0][engine].frame)-offset)
                if size<=0:continue
                pieces[engine].append(result['physical_mean'][k,:size].cpu().numpy())
                for j in range(5):candidates[j][engine].append(result['member_physical_predictions'][j,k,:size].cpu().numpy())
    frames=[]
    for engine in engines:
        own=series[0][engine].frame.copy();own['prediction_egthdm_c']=np.concatenate(pieces[engine])
        for j,seed in enumerate(SEEDS):own[f'candidate_seed_{seed}_c']=np.concatenate(candidates[j][engine])
        frames.append(own.loc[own.is_initial_reference.eq(0)])
    prediction=pd.concat(frames,ignore_index=True).sort_values(KEY).reset_index(drop=True)
    expected=expected.sort_values(KEY).reset_index(drop=True)
    if prediction.duplicated(KEY).any()or not prediction[KEY].equals(expected[KEY]):
        raise ValueError('Ensemble endpoints differ from expected physical endpoints')
    if not np.array_equal(prediction.target_egthdm_c.to_numpy(),expected.target_egthdm_c.to_numpy()):
        raise ValueError('Scoring labels differ at equal physical endpoints')
    if not np.isfinite(prediction.prediction_egthdm_c).all():raise FloatingPointError('Nonfinite physical ensemble prediction')
    member_columns=[f'candidate_seed_{seed}_c'for seed in SEEDS]
    if np.max(np.abs(prediction.prediction_egthdm_c.to_numpy()-prediction[member_columns].to_numpy().mean(1)))>1e-9:
        raise AssertionError('Output is not the equal physical five-member mean')
    return prediction


_ensemble_pass=ensemble_pass
