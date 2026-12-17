"""Joint ten-sensor likelihood and eleven-dimensional Gaussian filtering."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from ..models.backbone import AbsoluteRUL
from .encoder import MaskAwarePatch
from ..utils import inverse_softplus


class HistoryEncoder(nn.Module):
    def __init__(self, hidden=32, depth=3, dropout=0.):
        super().__init__()
        self.backbone = AbsoluteRUL(num_sensors=10, temporal_patch_size=10,
            temporal_patch_stride=5, hidden_dim=hidden, depth=depth, num_heads=4,
            dropout=dropout, exposure_dim=0, readout="current", output_mode="direct",
            distribution_kernel=True)
        self.backbone.patch_embedding = MaskAwarePatch(self.backbone.patch_embedding)

    def forward(self, sequence, age, valid):
        self.backbone.patch_embedding.valid = valid
        return self.backbone(sequence, age, age.new_zeros((*age.shape, 0)), valid, return_feature=True)[0]


from ..models.gdnn.gdnn_model import install_gdnn
from .filter import scan
from .memory import GatedFourCascade

class ObservationModel(nn.Module):
    def __init__(self, initialization, target_scale, geometry_beta=.5, hidden=32, depth=3, dropout=0., clock_units=None):
        nn.Module.__init__(self)
        self.target_scale, self.modes, self.hidden_dim = float(target_scale), 4, hidden
        self.encoder = HistoryEncoder(hidden, depth, dropout)
        self.history = nn.Sequential(nn.Linear(68, 24), nn.Tanh())
        self.observation_context = nn.Sequential(nn.Linear(hidden+46, 24), nn.Tanh())
        self.register_buffer('observation_clock_scale', None)
        self.offset = nn.Linear(24, 10)
        self.sensitivity_delta = nn.Linear(24, 10)
        self.noise_scale = nn.Linear(24, 1)
        for layer in [self.offset, self.sensitivity_delta, self.noise_scale]:
            nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
        nn.init.constant_(self.noise_scale.bias, inverse_softplus(1.))
        self.sensitivity = nn.Parameter(torch.tensor(initialization['sensitivity'], dtype=torch.float32))
        covariance = torch.tensor(initialization['covariance'], dtype=torch.float32)
        chol = torch.linalg.cholesky(covariance)
        raw = torch.tril(chol, diagonal=-1)+torch.diag(torch.log(torch.expm1(chol.diagonal())))
        indices = torch.tril_indices(10, 10)
        self.register_buffer('covariance_indices', indices, persistent=False)
        self.covariance_raw = nn.Parameter(raw[indices[0], indices[1]])
        self.control = nn.Sequential(nn.Linear(11, 24), nn.Tanh())
        self.drift = nn.Linear(24, 1)
        nn.init.zeros_(self.drift.weight); nn.init.constant_(self.drift.bias, -.03)
        self.process = nn.Linear(24, 1)
        nn.init.zeros_(self.process.weight); nn.init.constant_(self.process.bias, inverse_softplus(.5))
        self.events = nn.Sequential(nn.Linear(2, 24), nn.Tanh(), nn.Linear(24, 6))
        nn.init.zeros_(self.events[-1].weight); nn.init.zeros_(self.events[-1].bias)
        with torch.no_grad():
            self.events[-1].bias[0] = .1
            self.events[-1].bias[1] = inverse_softplus(9.)
        rates = torch.logspace(math.log10(1/30), math.log10(1/2), 4)
        increments = torch.cat([rates[:1], rates[1:]-rates[:-1]])
        self.rate_raw = nn.Parameter(torch.log(torch.expm1(increments)))
        self.initial_recovery = nn.Linear(2, 4)
        nn.init.zeros_(self.initial_recovery.weight); nn.init.zeros_(self.initial_recovery.bias)
        self.install_variance_raw = nn.Parameter(torch.tensor(inverse_softplus(100.)))
        install_gdnn(self, geometry_beta)
        if clock_units is not None:
            self.configure_observation_clocks(clock_units)

    def configure_observation_clocks(self, units):
        """Restore direct time conditioning without changing other modules."""
        scales = torch.as_tensor(units, dtype=torch.float32)
        if scales.shape != (2,) or not bool(torch.isfinite(scales).all() & (scales > 0).all()):
            raise ValueError('Two positive finite observation clock units are required')
        self.observation_context = nn.Sequential(nn.Linear(self.hidden_dim+48, 24), nn.Tanh())
        self.observation_clock_scale = scales

    def event_terms(self, batch):
        event = self.events(batch['event_context'])
        logits = event[..., 2:]
        return (torch.tanh(event[..., 0]),
                (F.softplus(event[..., 1])+.01)/(self.target_scale**2),
                torch.tanh(logits)/self.modes)

    def process_condition(self, previous, initial):
        pieces = [previous, initial[..., None]]
        return self.control(torch.cat(pieces, -1))

    def observation_parameters(self, batch, amp=False):
        b, t = batch['active'].shape
        sequence = batch['sequence'].reshape(-1, 10, batch['sequence'].shape[-1])
        age = batch['sequence_age'].reshape(-1, batch['sequence_age'].shape[-1])
        valid = batch['valid'].reshape_as(age)
        nonempty = batch['active'].reshape(-1) & valid.any(-1)
        feature = sequence.new_zeros((b*t, self.hidden_dim))
        with torch.autocast(device_type=sequence.device.type, dtype=torch.bfloat16, enabled=amp):
            if bool(nonempty.any()):
                feature[nonempty] = self.encoder(sequence[nonempty], age[nonempty], valid[nonempty]).float()
        feature = feature.reshape(b, t, -1)
        hist = self.history(batch['history'])
        previous = torch.cat([batch['previous_x'][:, None], batch['x'][:, :-1]], 1)
        pieces = [feature, hist]
        pieces.extend([previous-batch['initial_x'][:, None], batch['initial_x'][:, None].expand(-1, t, -1),
                       batch['initial'][..., None], batch['age'][..., None]])
        if self.observation_clock_scale is not None:
            clocks = torch.stack([torch.log1p(batch['day']), torch.log1p(batch['dt'])], -1)
            pieces.append(clocks/self.observation_clock_scale)
        context = self.observation_context(torch.cat(pieces, -1))
        offset = self.offset(context)
        sensitivity = self.sensitivity[None, None]+self.sensitivity_delta(context)
        scale = F.softplus(self.noise_scale(context).squeeze(-1))+1e-4
        indices = self.covariance_indices
        raw = self.covariance_raw.new_zeros((10, 10)).index_put((indices[0], indices[1]), self.covariance_raw)
        lower = torch.tril(raw, diagonal=-1)+torch.diag(F.softplus(raw.diagonal())+1e-4)
        base_cov = lower@lower.T+torch.eye(10, device=lower.device)*1e-5
        covariance = scale[..., None, None]*base_cov[None, None]
        mask = batch['sensor_valid']
        covariance = covariance*mask[..., :, None]*mask[..., None, :]+torch.diag_embed(1.-mask)
        identity = torch.eye(10, device=raw.device)[None, None].expand(b, t, -1, -1)
        observation = torch.cat([sensitivity[..., None], identity], -1)*mask[..., None]
        y = (batch['x']-batch['initial_x'][:, None]-offset)*mask
        return y, observation, covariance, base_cov, hist, previous



    def rates(self):
        return torch.cumsum(F.softplus(self.rate_raw), 0)+1e-5

    def initial_memory(self, batch):
        return torch.tanh(self.initial_recovery(batch["initial_event"]))

    def observation_loss(self, batch, amp=False):
        y, h, noise, base_cov, _, _ = self.observation_parameters(batch, amp)
        # Current EGT is used ONLY here as a supervised training label.
        delta = batch["target"]-batch["initial"]
        residual = y-h[..., 0]*delta[..., None]
        mask = batch["sensor_valid"]
        # Marginal difference covariance includes both current and first error.
        reference = base_cov[None, None]*mask[..., :, None]*mask[..., None, :]
        chol = torch.linalg.cholesky(noise+reference)
        whitened = torch.linalg.solve_triangular(chol, residual[..., None], upper=False).squeeze(-1)
        return .5*(whitened.square().sum(-1)+2.*torch.log(chol.diagonal(dim1=-2, dim2=-1)).sum(-1))/10.


class JointWashFilter(nn.Module):
    def __init__(self, initialization, target_scale, geometry_beta=.5, hidden=32, depth=3, dropout=0., clock_units=None):
        super().__init__()
        self.base = ObservationModel(initialization, target_scale, geometry_beta, hidden, depth, dropout, clock_units)
        self.memory = GatedFourCascade(self.base.rates().detach())
        del self.base.rate_raw

    def observation_loss(self, batch, amp=False):
        return self.base.observation_loss(batch, amp)

    def forward(self, batch, state=None, amp=False):
        base = self.base
        y, h, noise, base_cov, hist, previous = base.observation_parameters(batch, amp)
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
            b = y.size(0)
            mean = y.new_zeros((b, 11))
            upper = y.new_zeros((b, 1, 11))
            lower = torch.cat([y.new_zeros((b, 10, 1)), base_cov[None].expand(b, -1, -1)], -1)
            covariance = torch.cat([upper, lower], -2)
            state = mean, covariance, base.initial_memory(batch)
        output = scan(y, h, noise, drift, process, jump, injection, jump_var, batch['dt'],
                      self.memory.transition(batch['dt']), batch['initial'], batch['known'], batch['active'], *state)
        numerator = torch.cholesky_solve(h[..., :1], torch.linalg.cholesky(noise))
        information = (h[..., 0]*numerator.squeeze(-1)).sum(-1)
        measurement = batch['initial']+(y*numerator.squeeze(-1)).sum(-1)/information.clamp_min(1e-8)
        return output[:3], output[3:], measurement
