"""Actual-width shared-gate cascades for the memory-order sensitivity study.

GDNN, the age-bounded35 observation heads, ten-sensor Gaussian likelihood,
eleven-dimensional filter and process conditioner retain their production
definitions. Only the event-response width and its finite cascade change.
Fresh shared tensors are aligned with the accepted production initialization;
no learned checkpoint is read by this module.
"""
from __future__ import annotations

import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F

from ..joint_observation.factory import create_model as create_production_model
from ..joint_observation.model import (
    HistoryEncoder,
    JointWashFilter,
    ObservationModel,
)
from ..models.gdnn.gdnn_model import install_gdnn
from ..observation_stability.obs_feature_age_bounded35_model import (
    install as install_age35,
    observation_parameters,
)
from ..utils import inverse_softplus


ORDERS = (1, 2, 4, 8, 16)


def _check_order(order):
    if isinstance(order, bool) or int(order) != order or int(order) not in ORDERS:
        raise ValueError(f"Order must be one of {ORDERS}")
    return int(order)


def normalized_hadamard(order, prototype):
    """Use exactly the production Kronecker construction at order four."""
    order = _check_order(order)
    if order == 1:
        return prototype.new_ones((1, 1))
    h2 = prototype.new_tensor([[1., 1.], [1., -1.]])/math.sqrt(2.)
    result = h2
    for _ in range(1, int(math.log2(order))):
        result = torch.kron(result, h2)
    return result


class GatedCascade(nn.Module):
    """p-level cascade with a shared positive retention and bounded coupling.

The parameters are production *fresh* gate logits, independent of p. For p=1
the coupling is a buffer because the one-dimensional shift is zero. This
avoids a nonidentifiable trainable parameter and the degenerate rate-band
initialization obtained by taking min/max of a one-element rate grid.
"""
    def __init__(self, order, logit_retention, logit_coupling):
        super().__init__()
        self.order = _check_order(order)
        retention = torch.as_tensor(logit_retention).detach().clone()
        coupling = torch.as_tensor(logit_coupling).detach().clone()
        if retention.numel() != 1 or coupling.numel() != 1:
            raise ValueError("The common retention and coupling must be scalars")
        if not bool(torch.isfinite(retention).all() & torch.isfinite(coupling).all()):
            raise ValueError("Fresh gate logits must be finite")
        self.logit_retention = nn.Parameter(retention.reshape(()))
        if self.order == 1:
            self.register_buffer("logit_coupling", coupling.reshape(()))
        else:
            self.logit_coupling = nn.Parameter(coupling.reshape(()))
        self.register_buffer("feature_mix", normalized_hadamard(self.order, retention))

    def scales(self):
        center = F.softplus(-self.logit_retention)
        radius = center*torch.sigmoid(self.logit_coupling)
        return center, radius

    def transition(self, elapsed):
        _, radius = self.scales()
        log_retain = elapsed*F.logsigmoid(self.logit_retention)
        retain = torch.exp(log_retain)
        gain = elapsed*radius
        zero, one = torch.zeros_like(gain), torch.ones_like(gain)
        if self.order <= 4:
            # Keep the exact production arithmetic at p=4, including its
            # polynomial terms, so the zero-round reference check is bitwise.
            powers = [one, gain, gain.square()/2, gain.pow(3)/6]
            rows = [torch.stack([powers[j-i] if j >= i else zero
                                 for j in range(self.order)], -1)
                    for i in range(self.order)]
            gated = retain[..., None, None]*torch.stack(rows, -2)
        else:
            # Evaluate exp(-a*u)*(rho*u)^k/k! in the log domain for long gaps.
            # Multiplying a separately underflowed gate by a large power can
            # otherwise create NaNs at high order, even though the result is
            # finite. elapsed=0 is handled without log(0) or masked NaN grads.
            log_gain = torch.log(gain.clamp_min(torch.finfo(gain.dtype).tiny))
            terms = [retain]
            for degree in range(1, self.order):
                value = torch.exp(log_retain+degree*log_gain-math.lgamma(degree+1))
                terms.append(torch.where(gain > 0, value, zero))
            rows = [torch.stack([terms[j-i] if j >= i else zero
                                 for j in range(self.order)], -1)
                    for i in range(self.order)]
            gated = torch.stack(rows, -2)
        return self.feature_mix.T@gated@self.feature_mix

    def generator(self):
        center, radius = self.scales()
        shift = center.new_zeros((self.order, self.order))
        if self.order > 1:
            index = torch.arange(self.order-1, device=center.device)
            shift[index, index+1] = 1
        matrix = -center*torch.eye(self.order, dtype=center.dtype, device=center.device)+radius*shift
        return self.feature_mix.T@matrix@self.feature_mix

    def describe(self):
        center, radius = self.scales()
        return dict(
            levels=self.order,
            center_per_day=float(center.detach().cpu()),
            radius_per_day=float(radius.detach().cpu()),
            relative_radius=float((radius/center).detach().cpu()),
            guaranteed_contraction_per_day=float((center-radius if self.order > 1 else center).detach().cpu()),
            propagation_parameters=1 if self.order == 1 else 2,
            coupling_active=self.order > 1,
            mixed_basis="normalized Hadamard",
            event_amplitude_normalization=f"tanh(logits)/{self.order}",
        )


class OrderObservationModel(nn.Module):
    """The final Age35 model, built with the actual event/state width p."""
    observation_parameters = observation_parameters
    event_terms = ObservationModel.event_terms
    process_condition = ObservationModel.process_condition
    initial_memory = ObservationModel.initial_memory
    observation_loss = ObservationModel.observation_loss

    def __init__(self, initialization, target_scale, order, geometry_beta, clock_units):
        super().__init__()
        self.target_scale = float(target_scale)
        self.modes, self.hidden_dim = _check_order(order), 32
        self.encoder = HistoryEncoder(hidden=32, depth=3, dropout=0.)
        units = torch.as_tensor(clock_units, dtype=torch.float32)
        if units.shape != (2,) or not bool(torch.isfinite(units).all() & (units > 0).all()):
            raise ValueError("Two positive fitted observation clock units are required")
        self.register_buffer("observation_clock_scale", units)
        self.offset = nn.Linear(35, 10)
        self.sensitivity_delta = nn.Linear(35, 10)
        self.noise_scale = nn.Linear(35, 1)
        for layer in (self.offset, self.sensitivity_delta, self.noise_scale):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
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
        nn.init.zeros_(self.drift.weight)
        nn.init.constant_(self.drift.bias, -.03)
        self.process = nn.Linear(24, 1)
        nn.init.zeros_(self.process.weight)
        nn.init.constant_(self.process.bias, inverse_softplus(.5))
        self.events = nn.Sequential(nn.Linear(2, 24), nn.Tanh(), nn.Linear(24, 2+self.modes))
        nn.init.zeros_(self.events[-1].weight)
        nn.init.zeros_(self.events[-1].bias)
        with torch.no_grad():
            self.events[-1].bias[0] = .1
            self.events[-1].bias[1] = inverse_softplus(9.)
        self.initial_recovery = nn.Linear(2, self.modes)
        nn.init.zeros_(self.initial_recovery.weight)
        nn.init.zeros_(self.initial_recovery.bias)
        self.install_variance_raw = nn.Parameter(torch.tensor(inverse_softplus(100.)))
        install_gdnn(self, geometry_beta)


class OrderWashFilter(JointWashFilter):
    """Use the unchanged production filtering equations with a p-state memory."""
    def __init__(self, initialization, target_scale, order, geometry_beta,
                 clock_units, logit_retention, logit_coupling):
        nn.Module.__init__(self)
        self.base = OrderObservationModel(initialization, target_scale, order, geometry_beta, clock_units)
        self.memory = GatedCascade(order, logit_retention, logit_coupling)


def _digest(tensors):
    digest = hashlib.sha256()
    for key in sorted(tensors):
        tensor = tensors[key].detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def describe_order(model):
    return dict(
        variant=f"p{model.base.modes}",
        order=model.base.modes,
        parameters=sum(parameter.numel() for parameter in model.parameters()),
        GDNN_parameters=sum(parameter.numel() for parameter in model.base.encoder.parameters()),
        Gaussian_state_dimension=11,
        measurement_dimension=10,
        event_output_dimension=2+model.base.modes,
        initial_memory_dimension=model.base.modes,
        observation_raw_condition_dimension=34,
        observation_lifted_condition_dimension=35,
        **model.memory.describe(),
    )


def create_model(frame, engines, scaler, args):
    """Return a from-scratch order variant and TRAIN-only observation fit.

The accepted production constructor determines common initial tensors and
the post-construction RNG state. The actual p-width architecture is created
inside a forked RNG context. Shared fresh tensors are copied exactly; p-width
event outputs and initial-memory heads retain their declared zero start.
No learned model or source checkpoint is involved.

The returned model already contains the final Age35 observation heads.
The experiment runner must not call the production Age35 installer again.
"""
    order = _check_order(args.order)
    fresh, initialization = create_production_model(frame, engines, scaler, args)
    install_age35(fresh)
    reference = {key: value.detach().clone() for key, value in fresh.state_dict().items()}
    clock_units = fresh.base.observation_clock_scale.detach().cpu().tolist()
    with torch.random.fork_rng(devices=[]):
        model = OrderWashFilter(
            initialization, scaler.target_scale, order, args.geometry_beta, clock_units,
            fresh.memory.logit_retention.detach(), fresh.memory.logit_coupling.detach(),
        ).to(args.device)
    actual = model.state_dict()
    if set(actual) != set(reference):
        raise AssertionError(f"Unexpected state keys: {set(actual)^set(reference)}")
    resized = {'base.events.2.weight', 'base.events.2.bias',
               'base.initial_recovery.weight', 'base.initial_recovery.bias', 'memory.feature_mix'}
    shared = {key: value for key, value in reference.items() if key not in resized}
    for key, value in shared.items():
        if actual[key].shape != value.shape or actual[key].dtype != value.dtype:
            raise AssertionError("A shared tensor changed shape/dtype: "+key)
        actual[key] = value
    # Keep the common immediate jump and variance at exactly the original
    # initial values. All delayed-coordinate outputs start at zero for all p.
    actual['base.events.2.weight'][:2] = reference['base.events.2.weight'][:2]
    actual['base.events.2.bias'][:2] = reference['base.events.2.bias'][:2]
    model.load_state_dict(actual, strict=True)
    state = model.state_dict()
    if any(not torch.equal(state[key], value) for key, value in shared.items()):
        raise AssertionError("A common fresh tensor was not preserved")
    if bool(torch.count_nonzero(model.base.events[-1].weight)) or bool(torch.count_nonzero(model.base.initial_recovery.weight)):
        raise AssertionError("Delayed event and initial-state heads must start at zero")
    if order == 4 and any(not torch.equal(value, state[key]) for key, value in reference.items()):
        raise AssertionError("Order-four reconstruction differs from production initial state")
    expected = 49812+28*(order-4)-(1 if order == 1 else 0)
    if sum(parameter.numel() for parameter in model.parameters()) != expected:
        raise AssertionError("Unexpected actual-width parameter count")
    model.initialization_audit = dict(
        fresh.initialization_audit,
        parameters=sum(parameter.numel() for parameter in model.parameters()),
        production_reference_initial_parameter_count=fresh.initialization_audit['parameters'],
        order=order,
        actual_width_architecture=True,
        learned_checkpoint_read=False,
        production_age35_installed=True,
        common_fresh_tensors_preserved_exact=True,
        common_fresh_sha256=_digest(shared),
        common_center_radius_initialization=True,
        p4_state_bitwise_equal_to_production=(order == 4),
        resized_tensor_names=sorted(resized),
        order_definition=describe_order(model),
    )
    model._order_sensitivity_audit = model.initialization_audit
    del fresh
    return model, initialization
