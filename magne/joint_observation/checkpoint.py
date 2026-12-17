"""Shared serialization metadata for the archived ablation reference.

Final MAGNE checkpoints use magne.current_model.load_model. The version here
also identifies the original complete-model reference in the ablation archive.
"""
import torch
from ..data.scaling import Scaler
from ..training.checkpoint import atomic_torch_save
from .factory import build_model

VERSION = 'observation_history68_cascade4_condition80_clockq95_distance_v3'
FORMAT = 'magne_condition80_clockq95_distance_v3'
INPUT_PREPROCESSING = {
    'initial_event': ['has_wash', 'log1p_days_since_wash'], 'history_input_dim': 68,
    'history_time_unit_days': 100, 'history_wash_increment': 0.1, 'history_divisor': 5,
    'history_routes': ['observation'], 'history_area_pairs': 66,
    'background_drift': 'affine_physical_rate', 'observation_condition_dim': 80,
    'observation_time_condition': ['installation_age', 'log1p_history_elapsed_days', 'log1p_observation_gap_days'],
    'observation_clock_units': 'training_engine_weighted_q95_log1p_days'}


def parameter_counts(model):
    total = sum(p.numel() for p in model.parameters())
    backbone = sum(p.numel() for p in model.base.encoder.parameters())
    return {'total':total,'backbone':backbone,'peripheral':total-backbone}


def model_args(args, model):
    result = {'modes':4,'dropout':0.,'hidden_dim':model.base.hidden_dim,
        'depth':len(model.base.encoder.backbone.blocks),'geometry_beta':args.geometry_beta}
    if model.base.observation_clock_scale is not None:
        result['clock_units'] = model.base.observation_clock_scale.detach().cpu().tolist()
    return result


def save_model(path, model, scaler, initialization, split, epoch, stage, args):
    if model.base.observation_clock_scale is None:
        raise ValueError('The retained model requires fitted observation clocks')
    if model.base.observation_context[0].in_features != INPUT_PREPROCESSING['observation_condition_dim']:
        raise ValueError('The retained checkpoint format requires an actual 80D observation layer')
    value = {'format': FORMAT, 'version': VERSION, 'state_dict': model.state_dict(),
        'input_preprocessing': INPUT_PREPROCESSING, 'scaler': scaler.to_dict(),
        'observation_initialization': initialization, 'model_args': model_args(args, model),
        'split': split, 'selected_epoch': epoch, 'stage': stage, 'memory': model.memory.describe(),
        'inference_settings': {'float32_matmul_precision': torch.get_float32_matmul_precision(), 'amp': args.amp}}
    atomic_torch_save(value, path)


def load_model(path, device='cpu'):
    value = torch.load(path, map_location=device, weights_only=False)
    if (value.get('format'), value.get('version')) != (FORMAT, VERSION):
        raise ValueError('Expected the retained MAGNE 80D checkpoint format')
    if value.get('input_preprocessing') != INPUT_PREPROCESSING:
        raise ValueError('Checkpoint preprocessing does not match the retained model')
    if 'clock_units' not in value['model_args']:
        raise ValueError('Checkpoint lacks fitted observation clock units')
    scaler = Scaler(**value['scaler'])
    model = build_model(value['observation_initialization'], scaler.target_scale,
                        device=device, **value['model_args'])
    if model.base.observation_context[0].in_features != INPUT_PREPROCESSING['observation_condition_dim']:
        raise ValueError('Checkpoint model width disagrees with its 80D input metadata')
    model.load_state_dict(value['state_dict'], strict=True)
    if model.base.observation_clock_scale.tolist() != value['model_args']['clock_units']:
        raise ValueError('Fitted clock units disagree with checkpoint metadata')
    return model.eval(), scaler, value
