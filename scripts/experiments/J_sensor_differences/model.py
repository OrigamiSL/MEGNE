"""Isolated noQ MAGNE with an event-gated20D sensor-difference jump.

The current observation determines an estimator compensation. The original
eleven-state Gaussian update and finite-order memory remain unchanged.
"""
from types import MethodType
import torch
from torch import nn
from torch.nn import functional as F
from magne.joint_observation.filter import scan

PARAMETERS=49807
BASE_PARAMETERS=49787
FORMAT='magne_noQ_J_sensor_differences20_v1'


def sensor_differences(batch):
    """[x_i-x_0, x_i-x_(i-1)] in the saved TRAIN sensor units,20D."""
    current=batch['x']
    previous=torch.cat([batch['previous_x'][:,None],current[:,:-1]],1)
    return torch.cat([current-batch['initial_x'][:,None],current-previous],-1)


def sensor_compensation(self,batch):
    """One normalized-margin scalar per observation, independent of event count."""
    return torch.tanh(self.sensor_jump(sensor_differences(batch)).squeeze(-1))


def forward(self,batch,state=None,amp=False):
    base=self.base
    y,h,noise,base_cov,hist,previous=base.observation_parameters(batch,amp)
    condition=base.process_condition(previous,batch['initial'])
    drift=base.drift(condition).squeeze(-1)/base.target_scale
    process=(F.softplus(base.process(condition).squeeze(-1))+.001)/base.target_scale**2
    immediate,variance,amplitude=base.event_terms(batch)
    delayed=(self.memory.transition(batch['event_age'])@amplitude[...,None]).squeeze(-1)
    mask=batch['event_mask']
    jump=((immediate+(amplitude-delayed).sum(-1))*mask).sum(-1)
    gate=(mask.sum(-1)>0)&batch['active']&(batch['known']<.5)
    jump=jump+torch.where(gate,self.sensor_compensation(batch),torch.zeros_like(jump))
    injection=(delayed*mask[...,None]).sum(-2)
    jump_var=(variance*mask).sum(-1)+batch['reinstall']*F.softplus(base.install_variance_raw)/base.target_scale**2
    if state is None:
        b=y.size(0)
        mean=y.new_zeros((b,11))
        upper=y.new_zeros((b,1,11))
        lower=torch.cat([y.new_zeros((b,10,1)),base_cov[None].expand(b,-1,-1)],-1)
        covariance=torch.cat([upper,lower],-2)
        state=mean,covariance,base.initial_memory(batch)
    output=scan(y,h,noise,drift,process,jump,injection,jump_var,batch['dt'],
                self.memory.transition(batch['dt']),batch['initial'],batch['known'],batch['active'],*state)
    numerator=torch.cholesky_solve(h[...,:1],torch.linalg.cholesky(noise))
    information=(h[...,0]*numerator.squeeze(-1)).sum(-1)
    measurement=batch['initial']+(y*numerator.squeeze(-1)).sum(-1)/information.clamp_min(1e-8)
    return output[:3],output[3:],measurement


def install(model_noQ):
    """Keep every old tensor/Parameter/RNG and add only zero[1,20] weights."""
    if sum(p.numel()for p in model_noQ.parameters())!=BASE_PARAMETERS:
        raise ValueError('Expected the49787-parameter noQ observation35 model')
    if model_noQ.base.events[-1].out_features!=5 or hasattr(model_noQ,'sensor_jump'):
        raise ValueError('Expected one fresh five-output noQ writer, without this adapter')
    before={k:v.detach().clone()for k,v in model_noQ.state_dict().items()}
    old_parameters={k:id(v)for k,v in model_noQ.named_parameters()}
    reference=next(model_noQ.parameters())
    layer=nn.Linear(20,1,bias=False,device='meta',dtype=reference.dtype).to_empty(device=reference.device)
    with torch.no_grad():layer.weight.zero_()
    model_noQ.sensor_jump=layer
    model_noQ.use_sensor_compensation=True
    model_noQ.sensor_compensation=MethodType(sensor_compensation,model_noQ)
    model_noQ.forward=MethodType(forward,model_noQ)
    after=model_noQ.state_dict()
    if set(after)-set(before)!={'sensor_jump.weight'}or set(before)-set(after):
        raise AssertionError('Unexpected adapter state keys')
    if any(not torch.equal(v,after[k])for k,v in before.items()):
        raise AssertionError('A retained tensor changed')
    if any(id(dict(model_noQ.named_parameters())[k])!=v for k,v in old_parameters.items()):
        raise AssertionError('An original Parameter object changed')
    if sum(p.numel()for p in model_noQ.parameters())!=PARAMETERS:
        raise AssertionError('Expected49807 parameters')
    model_noQ.sensor_jump_audit=dict(parameters=PARAMETERS,added_parameters=20,
        inputs=['current_minus_physical_engine_initial_sensors10','current_minus_previous_actual_sensors10'],
        head='tanh(Linear20_to1_without_bias)',initial_weights_exact_zero=True,
        event_gate='event_mask.any & active & not_known',one_write_per_observation_interval=True,
        normalized_margin_output=True,no_true_EGT_input=True,
        original_GDNN_and_11D_Gaussian_and_J_A_r0_D_unchanged=True)
    return model_noQ
