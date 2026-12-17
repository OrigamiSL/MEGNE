"""Actual-width nested response orders for the final noQ+20D-J MAGNE.

Only the finite response writer, initial memory and propagation width vary.
The reference order four is the accepted final architecture, not retrained here.
"""
from __future__ import annotations
from pathlib import Path
from types import MethodType
import copy,hashlib
import torch
from torch import nn
from magne.data.scaling import Scaler
from magne.joint_observation.factory import create_model as create_production
from magne.joint_observation.factory import build_model as build_production
from magne.observation_stability.obs_feature_age_bounded35_model import install as age35
from magne.observation_stability.no_wash_variance_model import install as noQ
from magne.observation_stability.no_wash_variance_model import event_terms
from magne.order_sensitivity.model import (
    ORDERS,OrderWashFilter,create_model as create_actual_width,
)
from magne.training.checkpoint import atomic_torch_save
from magne.utils import seed_all
from scripts.experiments.event_local_response.plan import build_event_plan
from scripts.experiments.J_sensor_differences import model as final_J

ROOT=Path(__file__).resolve().parents[3]
FAMILY='final_noQ_J20_nested_budget_order_v1'
FORMAT='magne_final_noQ_J20_order_study_v1'
REFERENCE_ORDER=4
RESIZED={'base.events.2.weight','base.events.2.bias',
         'base.initial_recovery.weight','base.initial_recovery.bias','memory.feature_mix'}


def check_order(order):
    if isinstance(order,bool)or int(order)!=order or int(order)not in ORDERS:
        raise ValueError(f'Expected finite response order in {ORDERS}')
    return int(order)


def parameter_count(order):
    p=check_order(order)
    # Each delayed mode contributes 24 weights+1 bias, and r0 contributes2+1.
    # A one-mode cascade has no identifiable coupling parameter.
    return final_J.PARAMETERS+28*(p-REFERENCE_ORDER)-int(p==1)


def initial_memory(self,batch):
    value=torch.tanh(self.initial_recovery(batch['initial_event']))
    return value if self.modes==REFERENCE_ORDER else value*(REFERENCE_ORDER/self.modes)


def _install_dynamic(full):
    """Remove only Q and attach the exact final J forward at actual width p."""
    p=check_order(full.base.modes)
    if p==REFERENCE_ORDER:
        return final_J.install(noQ(full))
    layer=full.base.events[-1]
    if layer.out_features!=p+2 or hasattr(full,'sensor_jump'):
        raise ValueError('Expected a fresh actual-width writer with J/Q/A outputs')
    row=torch.tensor([0,*range(2,p+2)],device=layer.weight.device)
    trimmed=nn.Linear(24,p+1,bias=True,device='meta',dtype=layer.weight.dtype).to_empty(device=layer.weight.device)
    with torch.no_grad():
        trimmed.weight.copy_(layer.weight.index_select(0,row))
        trimmed.bias.copy_(layer.bias.index_select(0,row))
    full.base.events[-1]=trimmed
    full.base.event_terms=MethodType(event_terms,full.base)
    full.base.initial_memory=MethodType(initial_memory,full.base)
    reference=next(full.parameters())
    head=nn.Linear(20,1,bias=False,device='meta',dtype=reference.dtype).to_empty(device=reference.device)
    with torch.no_grad():head.weight.zero_()
    full.sensor_jump=head
    full.use_sensor_compensation=True
    full.sensor_compensation=MethodType(final_J.sensor_compensation,full)
    full.forward=MethodType(final_J.forward,full)
    if sum(v.numel()for v in full.parameters())!=parameter_count(p):
        raise AssertionError('Actual order parameter count differs')
    return full


def definition(model):
    p=check_order(model.base.modes)
    memory=dict(model.memory.describe());memory['coupling_active']=p>1
    return dict(family=FAMILY,order=p,reference_order=REFERENCE_ORDER,
        reference_order_meaning='accepted p4 initial-memory normalized L1 capacity',
        parameters=sum(v.numel()for v in model.parameters()),
        GDNN_parameters=sum(v.numel()for v in model.base.encoder.parameters()),
        event_output_dimension=p+1,initial_memory_dimension=p,
        Gaussian_state_dimension=11,measurement_dimension=10,
        observation_raw_condition_dimension=34,observation_lifted_condition_dimension=35,
        sensor_compensation_input_dimension=20,sensor_compensation_added_parameters=20,
        sensor_compensation_once_per_event_observation_interval=True,
        wash_variance_head=False,event_variance_exact_zero=True,
        event_parameterization='A=tanh(event_logits)/p',
        initial_parameterization='r0=(reference_order/p)*tanh(initial_logits)',
        event_L1_bound=1.,initial_L1_bound=float(REFERENCE_ORDER),
        event_Taylor_coefficient_L2_bound=1.,
        initial_Taylor_coefficient_L2_bound=float(REFERENCE_ORDER),
        Taylor_coordinates='kappa=sqrt(p)*Q_p*A; initial coordinates analogously',
        nesting='duplicate p logits as two equal blocks; amplitudes halve; Taylor coefficients zero-pad',
        p4_exact_final_parameterization=True,**memory)


def create_model(frame,engines,scaler,args):
    """Fresh common initialization, TRAIN-only calibration and actual p widths.

    The p4 branch is exactly the final constructor. Other orders use the
    existing actual-width constructor, which preserves all shared fresh tensors
    and the reference constructor's post-initialization RNG state. No learned
    checkpoint is read and no data outside ``engines`` calibrates the model.
    """
    p=check_order(args.order)
    if p==REFERENCE_ORDER:
        model,initialization=create_production(frame,engines,scaler,args)
        model=age35(model);model=_install_dynamic(model)
    else:
        model,initialization=create_actual_width(frame,engines,scaler,args)
        rng=torch.get_rng_state().clone()
        model=_install_dynamic(model)
        if not torch.equal(rng,torch.get_rng_state()):
            raise AssertionError('Zero/meta adapters changed the fresh RNG state')
    model.order_definition=definition(model)
    model.initialization_audit.update(family=FAMILY,parameters=parameter_count(p),
        order=p,order_definition=model.order_definition,
        final_noQ_sensor_J20=True,learned_checkpoint_read=False,
        initial_L1_reference_budget=REFERENCE_ORDER)
    return model,initialization


def setup(frame,washes,split,args):
    """The final common.setup interface; only the response-order factory differs."""
    if args.variant!='J_two_differences':
        raise ValueError('Retain variant=J_two_differences for the final auxiliary objective')
    scaler=Scaler.fit(frame[frame.physical_engine_id.isin(split['fit'])])
    active=frame[frame.physical_engine_id.isin(split['fit']+split['validation'])]
    seed_all(args.seed+101)
    model,initialization=create_model(active,split['fit'],scaler,args)
    args.event_local_plan=build_event_plan(active,washes,split['fit'],scaler,chunk_size=args.chunk)
    audit=dict(model.initialization_audit,all_fit_scaler_train_only=True,
        initialization_kind='from_scratch',no_weights_inherited=True,auxiliary_weight=args.aux_weight)
    return model,scaler,initialization,copy.deepcopy(initialization),audit


def build_model(initialization,target_scale,*,order,geometry_beta,clock_units,
                logit_retention,logit_coupling,device='cpu'):
    p=check_order(order)
    if p==REFERENCE_ORDER:
        full=age35(build_production(initialization,target_scale,device='cpu',
            geometry_beta=geometry_beta,clock_units=clock_units))
    else:
        full=OrderWashFilter(initialization,target_scale,p,geometry_beta,clock_units,
            logit_retention,logit_coupling)
    return _install_dynamic(full).to(device)


def checkpoint(path,model,scaler,initialization,relative_initialization,split,args,epoch,signature,**extra):
    state=model.state_dict()
    atomic_torch_save(dict(format=FORMAT,family=FAMILY,order=model.base.modes,
        reference_order=REFERENCE_ORDER,variant='J_two_differences',
        state_dict=state,scaler=scaler.to_dict(),observation_initialization=initialization,
        relative_observation_initialization=relative_initialization,
        model_args=dict(geometry_beta=args.geometry_beta,
            clock_units=model.base.observation_clock_scale.detach().cpu().tolist()),
        order_definition=definition(model),split=split,selected_epoch=epoch,signature=signature,
        initialization_kind='from_scratch',parameters=parameter_count(model.base.modes),
        inference_settings=dict(amp=args.amp,float32_matmul_precision=torch.get_float32_matmul_precision()),
        **extra),path)


def restore(path,device='cpu'):
    value=torch.load(path,map_location='cpu',weights_only=False)
    if value.get('format')=='magne_J_sensor_difference_trial_v1':
        from scripts.experiments.J_sensor_differences.common import restore as restore_final
        return restore_final(path,device)
    if(value.get('format'),value.get('family'),value.get('reference_order'))!=(FORMAT,FAMILY,REFERENCE_ORDER):
        raise ValueError('Expected the independent final-J nested-order checkpoint')
    state=value['state_dict'];scaler=Scaler(**value['scaler']);p=check_order(value['order'])
    with torch.random.fork_rng(devices=[]):
        model=build_model(value.get('relative_observation_initialization',value['observation_initialization']),
            scaler.target_scale,order=p,logit_retention=state['memory.logit_retention'],
            logit_coupling=state['memory.logit_coupling'],**value['model_args'])
    model.load_state_dict(state,strict=True)
    if any(not torch.equal(v,model.state_dict()[k])for k,v in state.items()):
        raise AssertionError('Checkpoint tensors were not restored exactly')
    if sum(v.numel()for v in model.parameters())!=value['parameters'] or value['parameters']!=parameter_count(p):
        raise AssertionError('Checkpoint width/parameter budget differs')
    structural=definition(model)
    for key in ('order','parameters','event_output_dimension','initial_memory_dimension',
                'event_parameterization','initial_parameterization','event_L1_bound','initial_L1_bound'):
        if structural[key]!=value['order_definition'][key]:raise ValueError('Order family metadata differs: '+key)
    return model.to(device).eval(),scaler,value


load_model=restore
