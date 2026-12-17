"""CPU-only information-flow checks; no data fitting or training is launched."""
from __future__ import annotations

import copy
import json
import torch

from . import moment_only, volterra2, wasserstein2


def initialization(width):
    return dict(intercept=[0.]*width, sensitivity=[.05+.005*j for j in range(width)],
                covariance=(torch.eye(width)*.3).tolist())


def model_args():
    return dict(modes=4, hidden_dim=32, depth=3, dropout=0., geometry_beta=.5, clock_units=[1., 1.])


def raw_batch(pattern=(0., -5., 0., 0., 5.)):
    # Integer-valued pairs (5,0) and (3,4) have exactly equal squared norm.
    # Their five-point blocks have mean 0, variance 10 and different quantiles.
    b,t,v,w=1,3,10,20
    block=torch.tensor(pattern).repeat(w//5)
    levels=torch.arange(v).float()[None,None,:,None]*.25
    scales=(1+torch.arange(v).float()/10)[None,None,:,None]
    sequence=(block[None,None,None]*scales+levels).expand(b,t,v,w).clone()
    x=levels[...,0].expand(b,t,v).clone()  # Next point is the block's first value.
    return dict(sequence=sequence, sequence_age=torch.arange(w).float()[None,None].expand(b,t,w)/100,
        valid=torch.ones(b,t,w,dtype=torch.bool), x=x, previous_x=x[:,0].clone(),
        sensor_valid=torch.ones(b,t,v), active=torch.ones(b,t,dtype=torch.bool),
        initial=torch.full((b,t),.7),target=torch.full((b,t),.6),age=torch.ones(b,t),
        dt=torch.tensor([[1.,2.,3.]]),day=torch.tensor([[1.,3.,6.]]),known=torch.zeros(b,t),
        reinstall=torch.zeros(b,t), initial_event=torch.tensor([[1.,2.]]),
        event_age=torch.tensor([[[0.],[.5],[1.]]]),event_context=torch.ones(b,t,1,2)*.2,
        event_mask=torch.tensor([[[0.],[1.],[0.]]]),length=torch.tensor([3]))


def activate_heads(model):
    # Fresh heads are zero by design. Turn them on for this artificial check,
    # ensuring an invariance cannot pass merely because an input head is zero.
    with torch.no_grad():
        for name in ('offset','sensitivity_delta','noise_scale','drift','process'):
            layer=getattr(model.base,name)
            layer.weight.copy_(torch.randn_like(layer.weight)*.01)
        model.base.events[-1].weight.copy_(torch.randn_like(model.base.events[-1].weight)*.01)


def snapshot(model, batch):
    with torch.no_grad():
        output=model(batch)
        obs=model.base.observation_parameters(batch)
        condition=model.base.process_condition(obs[-1],batch['initial'])
        aux=model.observation_loss(batch)
        events=model.base.event_terms(batch)
    tensors=[]
    def flatten(value):
        if isinstance(value,torch.Tensor):tensors.append(value)
        elif isinstance(value,(list,tuple)):
            for item in value:flatten(item)
    flatten(output);flatten(obs);flatten(condition);flatten(aux);flatten(events)
    return tensors


def max_error(left,right):
    if len(left)!=len(right):raise AssertionError('Different result structures')
    return max(float((a-b).abs().max()) for a,b in zip(left,right))


def main():
    torch.set_num_threads(2);torch.manual_seed(2026)
    relative={k:v for k,v in initialization(10).items()if k!='intercept'}
    raw=raw_batch(); reordered=raw_batch((0.,0.,-5.,5.,0.)); reshaped=raw_batch((0.,-3.,-4.,4.,3.))
    results={}
    for module, init, name in [(moment_only,initialization(20),'only_d1'),
                               (wasserstein2,initialization(20),'wasserstein2')]:
        model=module.construct(relative,10.,module.VARIANT,2127,model_args(),absolute_initialization=init).eval()
        activate_heads(model)
        batch=module.prepare_batch(raw); permuted=module.prepare_batch(reordered)
        clean=snapshot(model,batch);other=snapshot(model,permuted)
        error=max_error(clean,other)
        if error>3e-5:raise AssertionError(f'{name}: raw order leaked: {error}')
        # No raw array is available to the actual model's forward.
        if 'sequence' in batch or 'initial_x' in batch or batch['x'].shape[-1]!=20:
            raise AssertionError('Raw sensor data survived the distribution boundary')
        shape_batch=module.prepare_batch(reshaped)
        shape_difference=float((batch['sequence_statistics']-shape_batch['sequence_statistics']).abs().max())
        if name=='only_d1':
            shape_error=max_error(clean,snapshot(model,shape_batch))
            if shape_error>3e-5:raise AssertionError(f'D1 recovered forbidden quantile shape: {shape_error}')
        else:
            shape_error=max_error(clean,snapshot(model,shape_batch))
            if shape_difference<=.01 or shape_error<=1e-7:
                raise AssertionError('W2 no longer carries a distinct empirical shape')
            pair=torch.cat([batch['sequence_statistics'][:,0,:,:1],
                            shape_batch['sequence_statistics'][:,0,:,:1]],2)
            _,bundle=model.base.encoder.backbone.patch_embedding.encode(pair,torch.ones(1,2,dtype=torch.bool))
            reference=(raw['sequence'][0,0,:,:10].sort(-1).values-
                       reshaped['sequence'][0,0,:,:10].sort(-1).values).square().mean()
            torch.testing.assert_close(bundle.moment_distance[0,0,1],reference,atol=2e-5,rtol=2e-5)
        # Strict reconstruction includes every learned tensor and produces
        # identical full outputs/auxiliary likelihoods on the same batch.
        restored=module.construct(relative,10.,module.VARIANT,2127,model_args(),absolute_initialization=init).eval()
        restored.load_state_dict(model.state_dict(),strict=True)
        restore_error=max_error(clean,snapshot(restored,batch))
        if restore_error!=0.:raise AssertionError('Reconstruction changed the model')
        model.zero_grad(set_to_none=True)
        prediction=model(batch)[0][0]
        loss=(prediction-batch['target']).square().mean()+model.observation_loss(batch).mean()
        loss.backward()
        gradients=[p.grad for p in model.parameters()if p.grad is not None]
        if not gradients or any(not bool(torch.isfinite(g).all())for g in gradients):
            raise AssertionError('The moment/distribution filter is not differentiable with finite gradients')
        results[name]=dict(order_max_error=error,equal_moments_different_shape_max_error=shape_error,
            shape_coordinate_difference=shape_difference,restore_max_error=restore_error,
            parameters=sum(p.numel()for p in model.parameters()),Gaussian_state_dimension=1,
            sensor_only_statistics=True,finite_CPU_backward=True)
    vnn=volterra2.construct(relative,10.,volterra2.VARIANT,2127,model_args(),
                            absolute_initialization=initialization(10)).eval()
    activate_heads(vnn)
    clean=snapshot(vnn,raw)
    poisoned=copy.deepcopy(raw)
    for key in ('initial_x','sensor_differences','current_minus_initial','current_minus_previous','history'):
        poisoned[key]=torch.full((1,3,20),1e6)
    poison_error=max_error(clean,snapshot(vnn,poisoned))
    if poison_error!=0.:raise AssertionError('A forbidden difference/reference field entered VNN')
    volterra2.audit_model(vnn)
    results['volterra2']=dict(forbidden_difference_fields_max_error=poison_error,
        parameters=sum(p.numel()for p in vnn.parameters()),Gaussian_state_dimension=1,
        sensor_difference_J_present=hasattr(vnn,'sensor_jump'))
    print(json.dumps(results,indent=2))
    return results


if __name__=='__main__':main()
