"""Final MAGNE observation heads with bounded endpoint conditions.

The 34 coordinates [GDNN32, known m0, installation age] undergo the injective
unit-norm homogeneous lift before the three actual-width affine heads.
Installation age uses the saved TRAIN age scale.
"""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F


def homogeneous_lift(context):
    """Map c to [c;1]/sqrt(1+||c||^2), retaining all input coordinates."""
    augmented = torch.cat([context, torch.ones_like(context[..., :1])], -1)
    return augmented/torch.linalg.vector_norm(augmented, dim=-1, keepdim=True)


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
    previous = torch.cat([batch['previous_x'][:, None], batch['x'][:, :-1]], 1)
    context = homogeneous_lift(torch.cat([feature, batch['initial'][..., None], batch['age'][..., None]], -1))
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
    return y, observation, covariance, base_cov, None, previous


def install(model):
    """Install only on a newly initialized production model, before training."""
    base = model.base
    if base.hidden_dim != 32 or base.observation_context[0].in_features != 80:
        raise ValueError('Expected a fresh retained 80D model with 32 GDNN features')
    names = ('offset', 'sensitivity_delta', 'noise_scale')
    for name in names:
        head = getattr(base, name)
        if head.in_features != 24 or bool(torch.count_nonzero(head.weight)):
            raise ValueError('Install only on fresh zero-head models, never learned checkpoints')
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    device, dtype = base.offset.weight.device, base.offset.weight.dtype
    for name in names:
        old = getattr(base, name)
        head = nn.Linear(35, old.out_features, device=device, dtype=dtype)
        with torch.no_grad():
            head.weight.zero_()
            head.bias.copy_(old.bias)
        setattr(base, name, head)
    del base.history
    del base.observation_context
    base.observation_parameters = MethodType(observation_parameters, base)
    after = model.state_dict()
    removed = {key for key in before if key.startswith(('base.history.', 'base.observation_context.'))}
    changed = {'base.'+name+'.weight' for name in names}
    if set(before)-set(after) != removed or set(after)-set(before):
        raise AssertionError('Unexpected added/removed state tensors')
    if any(not torch.equal(value, after[key]) for key, value in before.items()
           if key not in removed | changed):
        raise AssertionError('A retained initial tensor changed')
    if any(bool(torch.count_nonzero(getattr(base, name).weight)) for name in names):
        raise AssertionError('Scratch heads did not retain zero initial output')
    parameters = sum(p.numel() for p in model.parameters())
    if parameters != 49812:
        raise AssertionError(f'Unexpected parameter count: {parameters}')
    model._obs_feature_age_bounded35_audit = dict(
        parameters=parameters, raw_observation_condition_dim=34, lifted_condition_dim=35,
        observation_inputs=['full_GDNN_feature_32', 'known_initial_margin_1', 'known_installation_age_1'],
        age_definition="unchanged batch['age']: installation days divided by existing training age_scale",
        lift='[c;1]/sqrt(1+||c||^2)', homogeneous_coordinate=1,
        lift_unit_norm=True, lift_injective=True, lift_global_Lipschitz_bound=1,
        removed_tensor_names=sorted(removed), fresh_zero_head_weights=sorted(changed),
        unchanged_other_initial_tensors=True, trained_weights_inherited=False,
        history_module_removed=True, extra_context_Tanh_removed=True,
        direct_reference_sensor_condition=False, elapsed_or_gap_clock_condition=False,
        current_raw_Gaussian_unchanged=True, original_control_11_unchanged=True,
        GDNN_geometry_and_wash_unchanged=True, noise_positive_by_original_softplus=True)
    return model


def load_model(path, device='cpu'):
    """Strictly restore the final model from its self-contained checkpoint."""
    from ..data.scaling import Scaler
    from ..joint_observation.factory import build_model
    value = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(value, dict) or value.get('format') != 'magne_obs_feature_age_bounded35_v1':
        raise ValueError('Expected the independent age-bounded35 checkpoint format')
    if value.get('initialization_kind') != 'from_scratch':
        raise ValueError('The checkpoint must identify from-scratch training')
    required = {'state_dict', 'scaler', 'observation_initialization', 'model_args', 'input_preprocessing'}
    if required-set(value):
        raise ValueError('Missing model reconstruction fields')
    preprocessing=value['input_preprocessing']
    if (preprocessing.get('raw_observation_condition_dim'), preprocessing.get('observation_condition_dim')) != (34,35):
        raise ValueError('Wrong age-bounded35 observation dimensions')
    if preprocessing.get('observation_inputs') != ['full_GDNN_feature_32','known_initial_margin_1','known_installation_age_1']:
        raise ValueError('Checkpoint conditions disagree with the age-bounded35 definition')
    if 'clock_units' not in value['model_args']:
        raise ValueError('Missing production reconstruction clock metadata')
    scaler=Scaler(**value['scaler'])
    with torch.random.fork_rng(devices=[]):
        model=build_model(value['observation_initialization'],scaler.target_scale,
            device='cpu',**value['model_args'])
        model=install(model)
    expected=model.state_dict();state=value['state_dict']
    if set(state)!=set(expected):
        raise ValueError('Checkpoint state keys disagree with age-bounded35')
    for key,tensor in expected.items():
        stored=state[key]
        if not isinstance(stored,torch.Tensor) or stored.shape!=tensor.shape or stored.dtype!=tensor.dtype:
            raise ValueError('Checkpoint shape/dtype disagrees: '+key)
    model.load_state_dict(state,strict=True)
    if any(not torch.equal(tensor,model.state_dict()[key]) for key,tensor in state.items()):
        raise AssertionError('A checkpoint tensor was not restored exactly')
    if sum(p.numel() for p in model.parameters())!=49812:
        raise AssertionError('Restored parameter count differs')
    if model.base.observation_clock_scale.tolist()!=value['model_args']['clock_units']:
        raise ValueError('Stored clock tensor differs from its architecture metadata')
    model.scratch_inference_settings=dict(value.get('inference_settings',{}))
    model.scratch_checkpoint_audit=dict(format=value['format'],parameters=49812,
        state_tensors_restored_exact=len(state),source_checkpoint_required=False,
        all_temporary_construction_values_overwritten=True)
    return model.to(device).eval(),scaler,value
