"""Accepted fresh initialization for the retained 80D model.

The reference construction preserves the accepted random-number schedule;
it supplies initial tensors only, with no inference or learning route.
Actual history and process input layers retain their default initialization.
The observation layer uses all columns of its actual 80D initial tensor.
"""
import math
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
from ..utils import seed_all, inverse_softplus
from ..models.gdnn.gdnn_model import install_gdnn
from .model import HistoryEncoder, JointWashFilter
from .memory import GatedFourCascade

class _FreshReference(nn.Module):
    def __init__(self, initialization, target_scale, modes=4,
                 dropout=0., hidden=32, depth=3):
        super().__init__()
        self.target_scale, self.modes = float(target_scale), modes
        self.hidden_dim = hidden
        self.encoder = HistoryEncoder(hidden, depth, dropout)
        self.history = nn.Sequential(nn.Linear(156, 24), nn.Tanh())
        self.observation_context = nn.Sequential(nn.Linear(hidden+24+10+10+1+3, 24), nn.Tanh())
        self.offset = nn.Linear(24, 10)
        self.sensitivity_delta = nn.Linear(24, 10)
        self.noise_scale = nn.Linear(24, 1)
        for layer in [self.offset, self.sensitivity_delta, self.noise_scale]:
            nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
        nn.init.constant_(self.noise_scale.bias, inverse_softplus(1.))
        self.sensitivity = nn.Parameter(torch.tensor(initialization["sensitivity"], dtype=torch.float32))
        covariance = torch.tensor(initialization["covariance"], dtype=torch.float32)
        chol = torch.linalg.cholesky(covariance)
        raw = torch.tril(chol, diagonal=-1)+torch.diag(torch.log(torch.expm1(chol.diagonal())))
        indices = torch.tril_indices(10, 10)
        self.register_buffer('covariance_indices', indices, persistent=False)
        self.covariance_raw = nn.Parameter(raw[indices[0], indices[1]])
        self.control = nn.Sequential(nn.Linear(24+10+1, 24), nn.Tanh())
        self.drift = nn.Linear(24, 1)
        nn.init.zeros_(self.drift.weight); nn.init.constant_(self.drift.bias, -.03)
        self.process = nn.Linear(24, 1)
        nn.init.zeros_(self.process.weight); nn.init.constant_(self.process.bias, inverse_softplus(.5))
        self.events = nn.Sequential(nn.Linear(2, 24),
                                    nn.Tanh(), nn.Linear(24, 2+modes))
        nn.init.zeros_(self.events[-1].weight); nn.init.zeros_(self.events[-1].bias)
        with torch.no_grad():
            self.events[-1].bias[0] = .1
            self.events[-1].bias[1] = inverse_softplus(9.)
        initial_rates = torch.logspace(math.log10(1/30), math.log10(1/2), modes)
        increments = torch.cat([initial_rates[:1], initial_rates[1:]-initial_rates[:-1]])
        self.rate_raw = nn.Parameter(torch.log(torch.expm1(increments)))
        self.initial_recovery = nn.Linear(2, modes)
        nn.init.zeros_(self.initial_recovery.weight); nn.init.zeros_(self.initial_recovery.bias)
        self.install_variance_raw = nn.Parameter(torch.tensor(inverse_softplus(100.)))

    def rates(self):
        return torch.cumsum(F.softplus(self.rate_raw), 0)+1e-5


def initialize_model(initialization, target_scale, args, clock_units=None):
    if clock_units is None:
        raise ValueError('The retained 80D model requires fitted observation clock units')
    seed_all(args.seed+101)
    base = _FreshReference(initialization, target_scale).to(args.device)
    install_gdnn(base, args.geometry_beta)
    memory = GatedFourCascade(base.rates().detach())
    del base.rate_raw
    reference = {'base.'+k:v.detach().cpu().clone() for k,v in base.state_dict().items()}
    reference.update({'memory.'+k:v.detach().cpu().clone() for k,v in memory.state_dict().items()})
    del base, memory
    seed_all(args.seed+101)
    model = JointWashFilter(initialization, target_scale, args.geometry_beta)
    native = model.state_dict()
    changed = {k.rsplit('.',1)[0] for k,v in native.items() if k in reference and v.shape != reference[k].shape}
    shared = {k:reference[k] for k,v in native.items() if k in reference and v.shape == reference[k].shape and k.rsplit('.',1)[0] not in changed}
    model.load_state_dict({**native, **shared}, strict=True)
    if clock_units is not None:
        # Preserve the accepted common initialization/RNG schedule and copy
        # the complete actual-width observation tensor.
        with torch.random.fork_rng(devices=[]):
            model.base.configure_observation_clocks(clock_units)
        with torch.no_grad():
            for name in ['weight', 'bias']:
                key = 'base.observation_context.0.'+name
                getattr(model.base.observation_context[0], name).copy_(reference[key])
                shared[key] = reference[key]
        changed.discard('base.observation_context.0')
    digest=hashlib.sha256()
    for key in sorted(shared):
        digest.update(key.encode());digest.update(shared[key].numpy().tobytes())
    model.initialization_audit={'shared_initial_tensors':len(shared),'shared_sha256':digest.hexdigest(),
        'resized_modules_with_native_default_initialization':sorted(changed),
        'backbone_matches_fresh_control':all(torch.equal(v,reference[k]) for k,v in model.state_dict().items() if k.startswith('base.encoder.')),
        'parameters':sum(p.numel() for p in model.parameters())}
    if clock_units is not None:
        model.initialization_audit.update(observation_condition_dim=model.base.hidden_dim+48,
            clock_units=list(clock_units), clock_scale_basis='training weighted 95th percentile of log1p durations',
            observation_context_initialization='full actual-width reference layer')
    return model.to(args.device)
