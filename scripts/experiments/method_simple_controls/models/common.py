"""Install a native 32D history encoder without replacing the outer estimator."""
from __future__ import annotations
import hashlib
import importlib
import torch

METHODS = ("nonstationary", "timemixer", "cfc", "smolk", "tphate")
# The separate no-GDNN model has no native encoder and is constructed by the
# study's outer-model factory, rather than being disguised as another method.
VARIANTS = METHODS


def state_digest(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def install_encoder(model, variant, seed=2127, *, window=200, hidden=32, dropout=.1):
    """Replace only base.encoder, preserving every external tensor and RNG."""
    if variant not in METHODS:
        raise ValueError("Unknown native method: " + str(variant))
    if hasattr(model, "simple_method_audit"):
        raise ValueError("A simple method encoder is already installed")
    if hidden != 32 or model.base.hidden_dim != hidden:
        raise ValueError("The retained observation interface requires 32 history features")
    if hasattr(model, "sensor_jump") or bool(getattr(model, "use_sensor_compensation", False)):
        raise ValueError("Native method controls require the established no-difference interface")
    prefix = "base.encoder."
    outer = {name: value.detach().clone() for name, value in model.state_dict().items()
             if not name.startswith(prefix)}
    identities = {name: id(value) for name, value in model.named_parameters()
                  if not name.startswith(prefix)}
    prototype = next(model.base.encoder.parameters())
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    cpu_before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state_all() if devices else None
    module = importlib.import_module("." + variant, __package__)
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(int(seed))
        for device in devices:
            torch.cuda.default_generators[device].manual_seed(int(seed))
        encoder = module.Encoder(window=int(window), hidden=int(hidden), dropout=float(dropout))
        encoder = encoder.to(device=prototype.device, dtype=prototype.dtype)
    model.base.encoder = encoder
    after = {name: value for name, value in model.state_dict().items() if not name.startswith(prefix)}
    if set(after) != set(outer) or any(not torch.equal(value, after[name]) for name, value in outer.items()):
        raise AssertionError("Native encoder installation changed an external tensor")
    actual_parameters = dict(model.named_parameters())
    if any(id(actual_parameters[name]) != identity for name, identity in identities.items()):
        raise AssertionError("Native encoder installation replaced an external Parameter")
    if not torch.equal(cpu_before, torch.get_rng_state()):
        raise AssertionError("Native encoder construction changed the caller CPU RNG")
    if cuda_before is not None and any(not torch.equal(a, b) for a, b in zip(cuda_before, torch.cuda.get_rng_state_all())):
        raise AssertionError("Native encoder construction changed initialized CUDA RNG")
    model.simple_method_audit = dict(
        family="native_history_encoder_on_simple_absolute_observation_v1", variant=variant,
        constructor_seed=int(seed), constructor_kwargs=dict(window=int(window), hidden=int(hidden), dropout=float(dropout)),
        feature_dimension=int(hidden), native_forward_reused_exactly=True,
        encoder_input="Strict-past repaired sensors in fixed TRAIN robust units; native fixed scaler when declared",
        encoder_clock="Physical elapsed days", native_input_units_configured=variant not in ("nonstationary", "timemixer"),
        GDNN_encoder_removed=True, outer_tensor_count=len(outer), outer_state_sha256=state_digest(outer),
        outer_tensors_bitwise_equal=True, outer_Parameter_objects_identical=True,
        constructor_CPU_RNG_preserved=True, initialized_CUDA_RNG_preserved=True,
        constructor_does_not_initialize_CUDA=True,
        parameters=sum(parameter.numel() for parameter in model.parameters()),
        encoder_parameters=sum(parameter.numel() for parameter in encoder.parameters()),
        **module.PROFILE,
    )
    return model


def configure_input_units(frame, engines, scaler, model):
    """Reuse the existing FIT-only native StandardScaler for NST/TimeMixer."""
    variant = model.simple_method_audit["variant"]
    if variant not in METHODS:
        raise ValueError(variant)
    if variant not in ("nonstationary", "timemixer"):
        return None
    from magne.method_ablations.model import fit_native_input_units
    result = fit_native_input_units(frame, engines, scaler, model.base.encoder)
    result["shared_routes"] = ["strict_past_history_only"]
    result["raw_absolute_Gaussian_uses_existing_TRAIN_robust_units"] = True
    model.simple_method_audit["native_input_units_configured"] = True
    model.simple_method_audit["native_input_normalization"] = result
    return result
