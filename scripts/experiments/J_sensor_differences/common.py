"""Shared first-fold settings and fresh reconstruction for three variants."""
from pathlib import Path
import copy
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import torch
from magne.data.scaling import Scaler
from magne.joint_observation.cli import parser
from magne.joint_observation.factory import create_model,build_model
from magne.joint_observation.data import build_series as retained_series
from magne.observation_stability.obs_feature_age_bounded35_model import install as observation35
from magne.observation_stability.no_wash_variance_model import install as no_variance
from magne.utils import seed_all
from magne.training.checkpoint import atomic_torch_save
from scripts.experiments.event_local_response.plan import build_event_plan


OUT=ROOT/'results/J_sensor_differences'
VARIANTS=('fresh_noQ','J_two_differences','no_wash_absolute')
FORMAT='magne_J_sensor_difference_trial_v1'


def settings(variant,device='cuda:0'):
    args=parser().parse_args([])
    args.variant=variant;args.seed=2026;args.fold=1;args.cpu_threads=2
    args.device=torch.device(device);args.patience=5;args.aux_weight=0. if variant=='no_wash_absolute' else 1.
    args.output=OUT/variant/'seed_2026/fold_1'
    args.balanced_engine_batches=False;args.loss_normalization='actual_batch'
    return args


def series_for(variant,frame,washes,scaler,device):
    if variant=='no_wash_absolute':
        from .no_wash_absolute import build_series
        return build_series(frame,washes,scaler,device)
    return retained_series(frame,washes,scaler,device)


def setup(frame,washes,split,args):
    scaler=Scaler.fit(frame[frame.physical_engine_id.isin(split['fit'])])
    active=frame[frame.physical_engine_id.isin(split['fit']+split['validation'])]
    seed_all(args.seed+101)
    model,initialization=create_model(active,split['fit'],scaler,args)
    model=observation35(model);model=no_variance(model)
    relative_initialization=copy.deepcopy(initialization)
    common={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if args.variant=='J_two_differences':
        from .model import install
        model=install(model)
    elif args.variant=='no_wash_absolute':
        from .no_wash_absolute import install,fit_absolute_observation
        initialization=fit_absolute_observation(active,split['fit'],scaler)
        model=install(model,initialization)
    elif args.variant!='fresh_noQ':raise ValueError(args.variant)
    if args.variant!='no_wash_absolute':
        args.event_local_plan=build_event_plan(active,washes,split['fit'],scaler,chunk_size=args.chunk)
    gdnn_digest=hashlib.sha256()
    for key,value in sorted(model.state_dict().items()):
        if key.startswith('base.encoder.'):
            assert torch.equal(value.detach().cpu(),common[key])
            gdnn_digest.update(key.encode());gdnn_digest.update(value.detach().cpu().numpy().tobytes())
    audit=dict(variant=args.variant,parameters=sum(p.numel() for p in model.parameters()),
        GDNN_initial_tensors_unchanged=True,GDNN_initial_sha256=gdnn_digest.hexdigest(),
        all_fit_scaler_train_only=True,initialization_kind='from_scratch',
        no_weights_inherited=True,independent_wash_variance=False,
        initial_margin_reference_retained=True,
        gaussian_reference_path_retained=args.variant!='no_wash_absolute',
        auxiliary_weight=args.aux_weight)
    return model,scaler,initialization,relative_initialization,audit


def checkpoint(path,model,scaler,initialization,relative_initialization,split,args,epoch,signature,**extra):
    from magne.joint_observation.checkpoint import model_args
    atomic_torch_save(dict(format=FORMAT,variant=args.variant,state_dict=model.state_dict(),
        scaler=scaler.to_dict(),observation_initialization=initialization,
        relative_observation_initialization=relative_initialization,model_args=model_args(args,model),
        split=split,selected_epoch=epoch,signature=signature,initialization_kind='from_scratch',
        parameters=sum(p.numel() for p in model.parameters()),
        inference_settings=dict(amp=args.amp,float32_matmul_precision=torch.get_float32_matmul_precision()),
        **extra),path)


def restore(path,device='cpu'):
    value=torch.load(path,map_location='cpu',weights_only=True)
    if value.get('format')!=FORMAT:raise ValueError('Wrong isolated experiment format')
    scaler=Scaler(**value['scaler']);variant=value['variant']
    with torch.random.fork_rng(devices=[]):
        model=build_model(value['relative_observation_initialization'],scaler.target_scale,
            device='cpu',**value['model_args'])
        model=observation35(model);model=no_variance(model)
        if variant=='J_two_differences':
            from .model import install
            model=install(model)
        elif variant=='no_wash_absolute':
            from .no_wash_absolute import install
            model=install(model,value['observation_initialization'])
    model.load_state_dict(value['state_dict'],strict=True)
    assert all(torch.equal(t,model.state_dict()[k]) for k,t in value['state_dict'].items())
    assert sum(p.numel() for p in model.parameters())==value['parameters']
    return model.to(device).eval(),scaler,value
