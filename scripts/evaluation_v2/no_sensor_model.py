"""Strict no-GDNN ablation: known margin and wash-driven process only.

No sensor value, sensor quality flag, sensor history, GDNN feature, Gaussian
observation, reference-error state or observation-noise parameter is retained.
The production p4 event response and its irregular-time propagation are kept.
The background drift is conditioned only on the known initial margin.
"""
from __future__ import annotations

import hashlib

import torch
from torch import nn

from magne.joint_observation.factory import create_model as create_fresh_production_model
from magne.observation_stability.obs_feature_age_bounded35_model import install as install_age35


VARIANT = "model_no_gdnn_process_only"
CHECKPOINT_FORMAT = "magne_no_gdnn_process_only_v1"
EVENT_SOURCE_ROWS = (0, 2, 3, 4, 5)
FORWARD_INPUTS = (
    "initial", "initial_event", "event_context", "event_age", "event_mask",
    "dt", "known", "active",
)


def _digest(state):
    result = hashlib.sha256()
    for name in sorted(state):
        value = state[name].detach().cpu().contiguous()
        result.update(name.encode())
        result.update(value.numpy().tobytes())
    return result.hexdigest()


class ProcessOnlyBase(nn.Module):
    """Actual-width metadata drift and J+four-response event network."""

    def __init__(self, fresh_base):
        super().__init__()
        self.target_scale = float(fresh_base.target_scale)
        self.modes = 4
        if fresh_base.modes != self.modes or fresh_base.events[-1].out_features != 6:
            raise ValueError("Expected the production four-response event parameterization")
        # The newly declared one-input layer uses its actual native width.
        # Its retained bias and downstream drift start at the common fresh
        # production values. No raw-sensor weight columns are retained.
        self.control = nn.Sequential(nn.Linear(1, 24), nn.Tanh())
        self.drift = nn.Linear(24, 1)
        self.events = nn.Sequential(nn.Linear(2, 24), nn.Tanh(), nn.Linear(24, 5))
        self.initial_recovery = nn.Linear(2, 4)
        with torch.no_grad():
            self.control[0].bias.copy_(fresh_base.control[0].bias)
            self.drift.load_state_dict(fresh_base.drift.state_dict(), strict=True)
            self.events[0].load_state_dict(fresh_base.events[0].state_dict(), strict=True)
            self.events[-1].weight.copy_(fresh_base.events[-1].weight[list(EVENT_SOURCE_ROWS)])
            self.events[-1].bias.copy_(fresh_base.events[-1].bias[list(EVENT_SOURCE_ROWS)])
            self.initial_recovery.load_state_dict(fresh_base.initial_recovery.state_dict(), strict=True)

    def drift_rate(self, initial):
        """Normalized margin change per actual day, conditioned only on m0."""
        return self.drift(self.control(initial[..., None])).squeeze(-1)/self.target_scale

    def event_terms(self, batch):
        event = self.events(batch["event_context"])
        # Preserve the production J and four delayed-write transformations.
        return torch.tanh(event[..., 0]), torch.tanh(event[..., 1:])/self.modes

    def initial_memory(self, batch):
        return torch.tanh(self.initial_recovery(batch["initial_event"]))


class ProcessOnlyWashFilter(nn.Module):
    """Deterministic production margin propagation, without Gaussian updates.

The recurrent state is (accumulated margin change, four remaining-response
coordinates). The two zero output tensors are interface placeholders for
variance and observation gain. They carry no uncertainty interpretation.
The third return duplicates the process estimate solely for the shared
pass_sequences exporter; it is not a sensor-derived measurement.
"""

    def __init__(self, fresh):
        super().__init__()
        self.base = ProcessOnlyBase(fresh.base)
        self.memory = fresh.memory

    def observation_loss(self, batch, amp=False):
        raise ValueError("Process-only estimation has no observation NLL; set observation_warmup=0")

    def forward(self, batch, state=None, amp=False):
        base = self.base
        drift = base.drift_rate(batch["initial"])
        immediate, amplitude = base.event_terms(batch)
        delayed = (self.memory.transition(batch["event_age"])@amplitude[..., None]).squeeze(-1)
        mask = batch["event_mask"]
        jump = ((immediate+(amplitude-delayed).sum(-1))*mask).sum(-1)
        injection = (delayed*mask[..., None]).sum(-2)
        transition = self.memory.transition(batch["dt"])
        initial = batch["initial"]
        if state is None:
            state = initial.new_zeros(initial.size(0)), base.initial_memory(batch)
        mean, recovery = state
        predictions = []
        for index in range(initial.size(1)):
            advanced = (transition[:, index]@recovery[..., None]).squeeze(-1)
            change = drift[:, index]*batch["dt"][:, index]
            change = change+(recovery-advanced).sum(-1)+jump[:, index]
            prior = mean+change
            use = batch["active"][:, index] & (batch["known"][:, index] < .5)
            mean = torch.where(use, prior, mean)
            recovery = torch.where(batch["active"][:, index, None],
                                   advanced+injection[:, index], recovery)
            predictions.append(initial[:, index]+mean)
        prediction = torch.stack(predictions, 1)
        placeholder = torch.zeros_like(prediction)
        return (prediction, placeholder, placeholder), (mean, recovery), prediction


def describe_model(model):
    return dict(
        variant=VARIANT, family="strict_no_GDNN_process_only",
        parameters=sum(p.numel() for p in model.parameters()),
        GDNN_parameters=0, Gaussian_state_dimension=0, measurement_dimension=0,
        accumulated_margin_state_dimension=1, remaining_response_dimension=4,
        process_condition_inputs=["known_initial_margin"], process_condition_dimension=1,
        event_output_dimension=5, event_outputs=["immediate_J", "four_delayed_response_writes"],
        forward_inputs=list(FORWARD_INPUTS),
        raw_sensor_inputs=False, sensor_history_inputs=False, sensor_quality_inputs=False,
        observation_NLL=False, variance_output="zero compatibility placeholder",
        gain_output="zero compatibility placeholder",
        **model.memory.describe(),
    )


def create_model(frame, engines, scaler, args):
    """Build from scratch using fresh common event/drift/gate initial values.

The temporary production reference determines common fresh values and random
state, never learned weights. Its fitted sensor calibration is discarded; no
calibration tensor or sensor-dependent observation parameter survives here.
The replacement one-input control weight uses nn.Linear(1,24) initialization.
"""
    fresh, _discarded_observation_calibration = create_fresh_production_model(frame, engines, scaler, args)
    install_age35(fresh)
    reference = {key: value.detach().clone() for key, value in fresh.state_dict().items()}
    reference_audit = dict(fresh.initialization_audit)
    with torch.random.fork_rng(devices=[]):
        model = ProcessOnlyWashFilter(fresh)
    model = model.to(args.device)
    actual = model.state_dict()
    resized = {"base.control.0.weight", "base.events.2.weight", "base.events.2.bias"}
    shared = {key: value for key, value in actual.items() if key not in resized}
    if any(key not in reference or not torch.equal(value, reference[key]) for key, value in shared.items()):
        raise AssertionError("A retained common fresh tensor changed")
    for suffix in ("weight", "bias"):
        if not torch.equal(actual[f"base.events.2.{suffix}"],
                           reference[f"base.events.2.{suffix}"][list(EVENT_SOURCE_ROWS)]):
            raise AssertionError("The retained immediate/delayed event rows changed")
    if any(token in name for name, _ in model.named_modules()
           for token in ("encoder", "history", "observation", "offset", "sensitivity", "noise", "process")):
        raise AssertionError("A sensor/observation/variance module survived")
    if sum(p.numel() for p in model.parameters()) != 284:
        raise AssertionError("Unexpected process-only actual-width parameter count")
    removed = sorted(set(reference)-set(actual))
    model.initialization_audit = dict(
        variant=VARIANT, from_scratch=True, learned_checkpoint_read=False,
        parameters=284, forward_inputs=list(FORWARD_INPUTS),
        fresh_reference_initialization_audit=reference_audit,
        retained_common_initial_tensors=len(shared), shared_sha256=_digest(shared),
        retained_common_initial_tensors_preserved_exact=True,
        removed_tensor_names=removed,
        discarded_observation_calibration=True,
        control_weight_initialization="native default nn.Linear(1,24), inside forked CPU RNG",
        retained_event_output_source_rows=list(EVENT_SOURCE_ROWS),
        event_variance_output_removed=True, process_variance_head_removed=True,
        reinstall_variance_removed=True, observation_noise_parameters_removed=True,
        sensor_covariance_and_reference_error_state_removed=True,
        raw_sensor_condition_or_measurement=False, history_or_GDNN_condition=False,
        process_inputs=["known_initial_margin"],
        production_J_tanh_and_amplitude_tanh_over4_unchanged=True,
        production_initial_memory_tanh_unchanged=True,
        production_transition_and_response_accumulation_unchanged=True,
        actual_time_dt_and_event_age_used=True,
        optimization_objective="margin MSE only; observation_warmup=0",
        variance_and_gain_outputs="zero compatibility placeholders, not estimated confidence",
        third_forward_return="duplicate process prediction; not a sensor measurement",
        gradient_dependency={
            "control_and_drift":"m0-conditioned accumulated background drift",
            "events":"immediate event J and four delayed response writes",
            "initial_recovery":"remaining response at the initial timestamp",
            "memory_gate_logits":"propagation and release of initial/event response writes",
            "zero_start":"Some upstream gradients are zero at the fresh zero-output head start; all are connected to MSE and become active when response/drift readouts learn",
        },
        definition=describe_model(model),
    )
    model._no_sensor_audit = model.initialization_audit
    initialization = dict(
        variant=VARIANT, known_margin_scale_c=float(scaler.target_scale),
        sensor_calibration_retained=False, fresh_used_tensors_sha256=_digest(actual),
    )
    return model, initialization
