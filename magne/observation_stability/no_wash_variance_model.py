"""Strict, self-contained fixed-weight deletion of the wash-variance output.

J, A[4], r0, the four-mode cascade and all observation/process parameters are
retained. Checkpoints use a separate format; the legacy loader is unchanged.
"""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
from types import MethodType
import torch
from torch import nn

FORMAT = 'magne_obs_feature_age_bounded35_no_wash_variance_v1'
LEGACY_FORMAT = 'magne_obs_feature_age_bounded35_v1'
EVENT_ROW_MAP = (0,2,3,4,5)
PARAMETERS = 49787
_WEIGHT = 'base.events.2.weight'
_BIAS = 'base.events.2.bias'


def event_terms(self, batch):
    """The middle zero tensor preserves the existing filter/auxiliary API."""
    value = self.events(batch['event_context'])
    immediate = torch.tanh(value[...,0])
    amplitude = torch.tanh(value[...,1:])/self.modes
    return immediate, torch.zeros_like(immediate), amplitude


def _hash_tensor(tensor):
    value=tensor.detach().cpu().contiguous()
    digest=hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(tuple(value.shape)).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def install(model):
    """Delete only row1 of a full model's actual learned event output layer."""
    base=model.base
    layer=base.events[-1]
    if base.modes!=4 or not isinstance(layer,nn.Linear) or (layer.in_features,layer.out_features)!=(24,6):
        raise ValueError('Expected the original four-mode event writer with six outputs')
    if sum(p.numel() for p in model.parameters())!=49812:
        raise ValueError('Expected the original 49812-parameter observation35 model')
    before={k:v.detach().clone() for k,v in model.state_dict().items()}
    parameter_ids={k:id(v) for k,v in model.named_parameters()}
    # Meta construction/to_empty allocates the retained shape without drawing
    # unused random weights or resetting any original trained module.
    trimmed=nn.Linear(layer.in_features,len(EVENT_ROW_MAP),bias=True,
        device='meta',dtype=layer.weight.dtype).to_empty(device=layer.weight.device)
    index=torch.tensor(EVENT_ROW_MAP,device=layer.weight.device)
    with torch.no_grad():
        trimmed.weight.copy_(layer.weight.index_select(0,index))
        trimmed.bias.copy_(layer.bias.index_select(0,index))
    base.events[-1]=trimmed
    base.event_terms=MethodType(event_terms,base)
    after=model.state_dict()
    if set(after)!=set(before):
        raise AssertionError('Unexpected state-key change')
    retained={}
    for name,value in after.items():
        expected=before[name].index_select(0,index) if name in (_WEIGHT,_BIAS) else before[name]
        if not torch.equal(value,expected) or value.dtype!=expected.dtype:
            raise AssertionError('A retained learned value changed: '+name)
        retained[name]=_hash_tensor(value)
    for name,value in model.named_parameters():
        if name not in (_WEIGHT,_BIAS) and id(value)!=parameter_ids[name]:
            raise AssertionError('An unchanged Parameter object was replaced: '+name)
    if sum(p.numel() for p in model.parameters())!=PARAMETERS:
        raise AssertionError('Unexpected no-wash-variance parameter count')
    model.no_wash_variance_audit=dict(
        original_parameters=49812,parameters=PARAMETERS,deleted_parameters=25,
        source_event_output_layout=['J','Q','A1','A2','A3','A4'],
        event_output_layout=['J','A1','A2','A3','A4'],source_rows=list(EVENT_ROW_MAP),
        unchanged_state_tensors=len(before)-2,trimmed_state_tensors=2,
        all_retained_values_bitwise_equal=True,unchanged_parameter_objects_identical=True,
        event_variance_head_removed=True,event_variance_exact_zero=True,
        event_hidden_layer_unchanged=True,mean_and_memory_unchanged=True,
        GDNN_and_observation_and_base_process_unchanged=True,reinstall_variance_retained=True,
        retrained=False,reselected=False,retained_tensor_sha256=retained)
    return model


def _source_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _signature(derivation):
    return hashlib.sha256(json.dumps(derivation,sort_keys=True).encode()).hexdigest()


def migrate_checkpoint(value, source_checkpoint_sha256, source_checkpoint_path=None):
    """Return a new checkpoint dictionary; never overwrite or require its source.

    Epoch/optimizer-selection provenance belongs to the original full model.
    No performance metric is fabricated for the structurally derived model.
    """
    if not isinstance(value,dict) or value.get('format')!=LEGACY_FORMAT:
        raise ValueError('Migration requires an original full observation35 checkpoint')
    if value.get('initialization_kind')!='from_scratch':
        raise ValueError('Missing original from-scratch training provenance')
    digest=str(source_checkpoint_sha256)
    if len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Supply the exact lower-case original checkpoint SHA256')
    required={'state_dict','scaler','observation_initialization','model_args','input_preprocessing'}
    if required-set(value):
        raise ValueError('The original checkpoint lacks self-contained reconstruction fields')
    state=value['state_dict']
    if state[_WEIGHT].shape!=(6,24) or state[_BIAS].shape!=(6,):
        raise ValueError('Original event output shape differs')
    result=copy.deepcopy(value)
    for name in (_WEIGHT,_BIAS):
        index=torch.tensor(EVENT_ROW_MAP,device=state[name].device)
        result['state_dict'][name]=state[name].detach().index_select(0,index).clone()
    selection_keys=('selection_rule','selected_test_pooled_mae_c','epoch_eligibility',
        'selected_objective','selected_has_aux_updates','test_used_for_selection')
    source_selection={k:copy.deepcopy(value[k]) for k in selection_keys if k in value}
    source_selection.update(selected_epoch=value.get('selected_epoch'),stage=value.get('stage'),
        signature=value.get('signature'),metric_scope='Original full model before deleting Q')
    derivation=dict(kind='fixed_weight_event_variance_row_deletion',
        source_format=LEGACY_FORMAT,format=FORMAT,source_checkpoint_sha256=digest,
        source_checkpoint_path=None if source_checkpoint_path is None else str(source_checkpoint_path),
        source_training_signature=value.get('signature'),source_selected_epoch=value.get('selected_epoch'),
        source_event_rows=list(EVENT_ROW_MAP),removed_source_row=1,
        original_parameters=49812,parameters=PARAMETERS,deleted_parameters=25,
        implementation_sha256=_source_hash(),training_performed=False,reselection_performed=False)
    result.update(format=FORMAT,weights_origin='derived_by_deletion_without_training',
        derivation=derivation,signature=_signature(derivation),
        source_training_signature=value.get('signature'),source_selection_metadata=source_selection,
        selection_rule='Retain the source full-model epoch; no reselection after deleting wash Q')
    result.pop('selected_test_pooled_mae_c',None)
    result['architecture']=dict(result.get('architecture',{}),parameters=PARAMETERS,
        event_output_dim=5,event_output_layout=['J','A1','A2','A3','A4'],wash_event_variance=False)
    prep=result['input_preprocessing']
    prep.pop('GDNN_geometry_and_wash_unchanged',None)
    prep.update(parameters=PARAMETERS,GDNN_geometry_unchanged=True,
        wash_mean_memory_unchanged=True,wash_event_variance=False,event_output_dim=5)
    return result


convert_checkpoint=migrate_checkpoint


def load_model(path,device='cpu'):
    """Restore this format from its own tensors and saved calibration only."""
    from ..data.scaling import Scaler
    from ..joint_observation.factory import build_model
    from .obs_feature_age_bounded35_model import install as install_observation35
    value=torch.load(path,map_location='cpu',weights_only=False)
    if not isinstance(value,dict) or value.get('format')!=FORMAT:
        raise ValueError('Expected the independent no-wash-variance checkpoint format')
    if value.get('weights_origin')!='derived_by_deletion_without_training':
        raise ValueError('Expected explicit fixed-weight derivation provenance')
    required={'state_dict','scaler','observation_initialization','model_args',
        'input_preprocessing','derivation','source_selection_metadata'}
    if required-set(value):
        raise ValueError('Missing self-contained no-wash-variance reconstruction fields')
    derivation=value['derivation']
    if (derivation.get('format')!=FORMAT or derivation.get('source_format')!=LEGACY_FORMAT
        or derivation.get('source_event_rows')!=list(EVENT_ROW_MAP)
        or derivation.get('parameters')!=PARAMETERS or derivation.get('deleted_parameters')!=25
        or derivation.get('training_performed') is not False
        or derivation.get('reselection_performed') is not False
        or value.get('signature')!=_signature(derivation)):
        raise ValueError('Inconsistent fixed-weight derivation metadata')
    prep=value['input_preprocessing']
    if (prep.get('raw_observation_condition_dim'),prep.get('observation_condition_dim'))!=(34,35):
        raise ValueError('Wrong observation35 dimensions')
    if prep.get('observation_inputs')!=['full_GDNN_feature_32','known_initial_margin_1','known_installation_age_1']:
        raise ValueError('Wrong saved observation conditions')
    if prep.get('wash_event_variance') is not False or value.get('architecture',{}).get('event_output_dim')!=5:
        raise ValueError('The checkpoint does not identify the five-output event writer')
    if 'clock_units' not in value['model_args']:
        raise ValueError('Missing original reconstruction clock metadata')
    scaler=Scaler(**value['scaler'])
    with torch.random.fork_rng(devices=[]):
        model=build_model(value['observation_initialization'],scaler.target_scale,
            device='cpu',**value['model_args'])
        model=install_observation35(model)
        model=install(model)
    expected=model.state_dict();stored=value['state_dict']
    if set(expected)!=set(stored):
        raise ValueError('Checkpoint state keys disagree')
    for name,tensor in expected.items():
        candidate=stored[name]
        if not isinstance(candidate,torch.Tensor) or candidate.shape!=tensor.shape or candidate.dtype!=tensor.dtype:
            raise ValueError('Checkpoint shape/dtype disagrees: '+name)
        if not bool(torch.isfinite(candidate).all()):
            raise ValueError('Nonfinite saved parameter/buffer: '+name)
    model.load_state_dict(stored,strict=True)
    if any(not torch.equal(tensor,model.state_dict()[name])for name,tensor in stored.items()):
        raise AssertionError('A derived checkpoint tensor was not restored exactly')
    if sum(p.numel()for p in model.parameters())!=PARAMETERS:
        raise AssertionError('Unexpected restored parameter count')
    if model.base.observation_clock_scale.tolist()!=value['model_args']['clock_units']:
        raise ValueError('Stored clock tensor differs from the reconstruction metadata')
    model.no_wash_variance_audit.update(
        audit_scope='Self-contained derived checkpoint restored exactly; source row mapping recorded in derivation',
        retained_tensor_sha256={name:_hash_tensor(tensor)for name,tensor in model.state_dict().items()},
        source_checkpoint_sha256=derivation['source_checkpoint_sha256'])
    model.scratch_inference_settings=dict(value.get('inference_settings',{}))
    model.scratch_checkpoint_audit=dict(format=FORMAT,parameters=PARAMETERS,
        state_tensors_restored_exact=len(stored),source_checkpoint_required=False,
        all_temporary_construction_values_overwritten=True,
        weights_origin=value['weights_origin'],source_checkpoint_sha256=derivation['source_checkpoint_sha256'])
    return model.to(device).eval(),scaler,value
