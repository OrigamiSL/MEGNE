"""Reuse the p0 absolute sensor likelihood while retaining metadata wash dynamics."""
from types import MethodType
import torch
from torch.nn import functional as F
from magne.joint_observation.filter import scan
from scripts.experiments.J_sensor_differences.no_wash_absolute import (
    absolute_observation_parameters, absolute_observation_loss,
)


def forward(self, batch, state=None, amp=False):
    base = self.base
    y, h, noise, _, _, previous = base.observation_parameters(batch, amp)
    condition = base.process_condition(previous, batch['initial'])
    drift = base.drift(condition).squeeze(-1)/base.target_scale
    process = (F.softplus(base.process(condition).squeeze(-1))+.001)/base.target_scale**2
    immediate, variance, amplitude = base.event_terms(batch)
    delayed = (self.memory.transition(batch['event_age'])@amplitude[..., None]).squeeze(-1)
    mask = batch['event_mask']
    jump = ((immediate+(amplitude-delayed).sum(-1))*mask).sum(-1)
    injection = (delayed*mask[..., None]).sum(-2)
    jump_var = (variance*mask).sum(-1)+batch['reinstall']*F.softplus(base.install_variance_raw)/base.target_scale**2
    if state is None:
        mean = batch['initial'][:, 0, None].clone()
        covariance = y.new_zeros((len(mean), 1, 1))
        state = mean, covariance, base.initial_memory(batch)
    if state[0].shape[-1] != 1 or state[2].shape[-1] != 4:
        raise ValueError('Expected absolute scalar health and four retained wash coordinates')
    # The existing general Gaussian+memory scan supports one health coordinate.
    # Its output convention is initial+mean: absolute mean requires zero here.
    output = scan(y, h, noise, drift, process, jump, injection, jump_var, batch['dt'],
        self.memory.transition(batch['dt']), torch.zeros_like(batch['initial']),
        batch['known'], batch['active'], *state)
    numerator = torch.cholesky_solve(h, torch.linalg.cholesky(noise))
    information = (h[..., 0]*numerator[..., 0]).sum(-1)
    measurement = (y*numerator[..., 0]).sum(-1)/information.clamp_min(1e-8)
    measurement = torch.where(information > 1e-8, measurement, batch['initial'])
    return output[:3], output[3:], measurement


def install(model, initialization):
    if hasattr(model, 'sensor_jump'):
        raise ValueError('Construct the no-difference control before adding J20')
    base = model.base
    if base.offset.in_features != 35 or base.events[-1].out_features != 5:
        raise ValueError('Expected fresh age35/noQ model')
    retained = {k: v.detach().clone() for k, v in model.state_dict().items()
                if k.startswith(('base.events.', 'base.initial_recovery.', 'memory.'))}
    with torch.no_grad():
        base.sensitivity.copy_(base.sensitivity.new_tensor(initialization['sensitivity']))
        base.offset.bias.copy_(base.offset.bias.new_tensor(initialization['intercept']))
        covariance = base.covariance_raw.new_tensor(initialization['covariance'])
        chol = torch.linalg.cholesky(covariance-torch.eye(10, device=covariance.device)*1e-5)
        positive = chol.diagonal()-1e-4
        if not bool((positive > 0).all()):
            raise ValueError('Absolute calibration falls below the existing covariance floor')
        inverse = positive+torch.log(-torch.expm1(-positive))
        raw = torch.tril(chol, diagonal=-1)+torch.diag(inverse)
        indices = base.covariance_indices
        base.covariance_raw.copy_(raw[indices[0], indices[1]])
    base.observation_parameters = MethodType(absolute_observation_parameters, base)
    base.observation_loss = MethodType(absolute_observation_loss, base)
    model.forward = MethodType(forward, model)
    model.use_sensor_compensation = False
    if any(not torch.equal(v, model.state_dict()[k]) for k, v in retained.items()):
        raise AssertionError('Metadata wash writer or finite memory changed')
    model.absolute_observation_initialization = initialization
    model.simple_sensor_interface = 'p0_absolute10_with_retained_metadata_wash'
    return model
