"""Original engine-weighted training, selecting the matching local objective."""
import time
import torch
from magne.joint_observation.data import batch_chunk
from magne.joint_observation.training import groups_for,reduce_chunk_loss,pass_sequences as native


def pass_sequences(model,series,engines,scaler,args,optimizer=None,seed=0,objective='mse'):
    if optimizer is None or objective=='observation_nll' or args.aux_weight==0:
        return native(model,series,engines,scaler,args,optimizer,seed,objective)
    if args.variant=='J_two_differences':
        from .objective import EventLocalObjective
    else:
        from scripts.experiments.event_local_response.objective import EventLocalObjective
    local=EventLocalObjective(args.event_local_plan,scaler.target_scale)
    model.train();average_length=sum(len(series[e].frame)-1 for e in engines)/len(engines)
    groups=groups_for(series,engines,args.engine_batch,seed,
        balanced=getattr(args,'balanced_engine_batches',False))
    mean_batch_size=len(engines)/len(groups);normalization=getattr(args,'loss_normalization','actual_batch')
    main_total=main_weight=aux_total=aux_weight=0.;steps=0;began=time.time()
    for group in groups:
        maximum=max(len(series[e].frame) for e in group);state=None
        for offset in range(0,maximum,args.chunk):
            batch=batch_chunk(series,group,offset,args.chunk,args.window)
            optimizer.zero_grad(set_to_none=True);before=state
            (prediction,_,_),state,_=model(batch,state,args.amp)
            squared=(prediction-batch['target']).square()
            mask=batch['active']&(batch['known']<.5)
            weight=mask*average_length/batch['length'][:,None]
            auxiliary,aux_mask,_=local(model,batch,before,group,offset)
            counts=prediction.new_tensor([local.eligible_counts.get(engine,0) for engine in group])
            local_weight=aux_mask*average_length/counts.clamp_min(1)[:,None]
            loss=(reduce_chunk_loss(squared,weight,normalization,mean_batch_size)+
                  args.aux_weight*reduce_chunk_loss(auxiliary,local_weight,normalization,mean_batch_size))
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite experiment loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step();state=tuple(value.detach() for value in state)
            main_total+=float((squared.detach()*weight).sum());main_weight+=float(weight.sum())
            aux_total+=float((auxiliary.detach()*local_weight).sum());aux_weight+=float(local_weight.sum())
            steps+=1
            if steps%50==0:
                print(f'  [{args.variant}] chunks={steps} main={main_total/max(main_weight,1):.6f} '
                    f'local={aux_total/max(aux_weight,1):.6f} elapsed={time.time()-began:.0f}s',flush=True)
    local.assert_complete()
    args.last_event_local_statistics=dict(main_mse=main_total/max(main_weight,1),
        event_local_mse=aux_total/max(main_weight,1),
        event_local_mse_nonempty_engines=aux_total/max(aux_weight,1),
        covered_auxiliary_points=sum(local.points_seen.values()),
        expected_auxiliary_points=sum(local.eligible_counts.get(e,0) for e in engines),
        elapsed_seconds=time.time()-began)
    return args.last_event_local_statistics['main_mse']+args.aux_weight*args.last_event_local_statistics['event_local_mse'],None
