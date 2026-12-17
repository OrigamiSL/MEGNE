"""Accepted engine-weighted native passes with an explicit variant batcher.

The loops preserve geometry_simple_controls.training's grouping, weighting,
objective dispatch, truncated-BPTT boundary and gradient clipping. The only
data route is the caller's batcher; main, NLL and event-local objectives all
consume the same returned dictionary. This module never reads raw sensor
series or constructs a second auxiliary batch.
"""
import time

import numpy as np
import pandas as pd
import torch

from magne.joint_observation.training import groups_for, reduce_chunk_loss


def _ordinary_pass(model, series, engines, scaler, args, optimizer=None, seed=0,
                   objective='mse', *, batcher):
    training = optimizer is not None
    model.train(training)
    rows = []
    losses = total_weight = 0.
    average_length = sum(len(series[e].frame)-1 for e in engines)/len(engines)
    groups = groups_for(series, engines, args.engine_batch, seed if training else None,
        balanced=training and getattr(args, 'balanced_engine_batches', False))
    mean_batch_size = len(engines)/len(groups)
    normalization = getattr(args, 'loss_normalization', 'actual_batch')
    began = time.time()
    steps = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for group in groups:
            maximum = max(len(series[e].frame) for e in group)
            state = None
            pieces = {e:[] for e in group}
            for offset in range(0, maximum, args.chunk):
                batch = batcher(series, group, offset, args.chunk, args.window)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                if objective == 'observation_nll':
                    point_loss = model.observation_loss(batch, args.amp)
                else:
                    (prediction, variance, gain), state, measurement = model(batch, state, args.amp)
                    point_loss = (prediction-batch['target']).square()
                mask = batch['active'] & (batch['known'] < .5)
                weight = mask*average_length/batch['length'][:,None]
                loss = reduce_chunk_loss(point_loss, weight, normalization, mean_batch_size)
                if training:
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite state-filter loss')
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                    optimizer.step()
                losses += float((point_loss.detach()*weight).sum())
                total_weight += float(weight.sum())
                steps += 1
                if training and steps % 50 == 0:
                    print(f'  [{objective}] chunks={steps} weighted_loss={losses/max(total_weight,1.):.6f} '
                          f'elapsed={time.time()-began:.0f}s', flush=True)
                if state is not None:
                    state = tuple(value.detach() for value in state)
                if not training:
                    if objective == 'observation_nll':
                        raise ValueError('Prediction evaluation uses the full MSE forward, not NLL-only')
                    for k, engine in enumerate(group):
                        size = min(args.chunk, len(series[engine].frame)-offset)
                        if size > 0:
                            pieces[engine].append(np.column_stack([
                                prediction[k,:size].float().cpu().numpy()*scaler.target_scale+scaler.target_center,
                                measurement[k,:size].float().cpu().numpy()*scaler.target_scale+scaler.target_center,
                                variance[k,:size].float().cpu().numpy()*scaler.target_scale**2,
                                gain[k,:size].float().cpu().numpy()]))
            if not training:
                for engine in group:
                    frame = series[engine].frame.copy()
                    values = np.concatenate(pieces[engine])
                    for j, name in enumerate(['prediction_egthdm_c', 'sensor_measurement_c',
                                             'posterior_variance_c2', 'observation_gain']):
                        frame[name] = values[:,j]
                    frame['effective_history'] = np.minimum(
                        np.arange(len(frame))-series[engine].values['start'].cpu().numpy()+1, args.window)
                    rows.append(frame[frame.is_initial_reference == 0])
    return losses/max(total_weight,1.), pd.concat(rows,ignore_index=True) if rows else None


def pass_sequences(model, series, engines, scaler, args, optimizer=None, seed=0,
                   objective='mse', *, batcher, auxiliary_class=None):
    """Run one native pass; ``batcher`` is the bound ``spec.batch_chunk``.

    ``auxiliary_class(plan, target_scale)`` may be supplied by the route. When
    omitted it uses the existing metadata objective for no-difference routes,
    or the existing J20 objective only for an explicitly difference-aware route.
    """
    if not callable(batcher):
        raise TypeError('An explicit variant batcher is required')
    if objective not in ('mse', 'observation_nll'):
        raise ValueError('Expected the retained NLL or MSE objective')
    if optimizer is None or objective == 'observation_nll' or args.aux_weight == 0:
        return _ordinary_pass(model, series, engines, scaler, args, optimizer, seed,
            objective, batcher=batcher)
    if auxiliary_class is None:
        if args.use_sensor_differences:
            from scripts.experiments.J_sensor_differences.objective import EventLocalObjective
        else:
            from scripts.experiments.event_local_response.objective import EventLocalObjective
        auxiliary_class = EventLocalObjective
    local = auxiliary_class(args.event_local_plan, scaler.target_scale)
    model.train()
    average_length = sum(len(series[e].frame)-1 for e in engines)/len(engines)
    groups = groups_for(series, engines, args.engine_batch, seed,
        balanced=getattr(args, 'balanced_engine_batches', False))
    mean_batch_size = len(engines)/len(groups)
    normalization = getattr(args, 'loss_normalization', 'actual_batch')
    main_total = main_weight = aux_total = aux_weight = 0.
    steps = 0
    began = time.time()
    for group in groups:
        maximum = max(len(series[e].frame) for e in group)
        state = None
        for offset in range(0, maximum, args.chunk):
            batch = batcher(series, group, offset, args.chunk, args.window)
            optimizer.zero_grad(set_to_none=True)
            before = state
            (prediction, _, _), state, _ = model(batch, state, args.amp)
            squared = (prediction-batch['target']).square()
            mask = batch['active'] & (batch['known'] < .5)
            weight = mask*average_length/batch['length'][:,None]
            auxiliary, aux_mask, _ = local(model, batch, before, group, offset)
            counts = prediction.new_tensor([local.eligible_counts.get(engine,0) for engine in group])
            local_weight = aux_mask*average_length/counts.clamp_min(1)[:,None]
            loss = (reduce_chunk_loss(squared, weight, normalization, mean_batch_size)+
                args.aux_weight*reduce_chunk_loss(auxiliary, local_weight, normalization, mean_batch_size))
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite final-variant loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            state = tuple(value.detach() for value in state)
            main_total += float((squared.detach()*weight).sum())
            main_weight += float(weight.sum())
            aux_total += float((auxiliary.detach()*local_weight).sum())
            aux_weight += float(local_weight.sum())
            steps += 1
            if steps % 50 == 0:
                print(f'  [{args.geometry_variant}] chunks={steps} main={main_total/max(main_weight,1):.6f} '
                      f'local={aux_total/max(aux_weight,1):.6f} elapsed={time.time()-began:.0f}s', flush=True)
    local.assert_complete()
    args.last_event_local_statistics = dict(main_mse=main_total/max(main_weight,1),
        event_local_mse=aux_total/max(main_weight,1),
        event_local_mse_nonempty_engines=aux_total/max(aux_weight,1),
        covered_auxiliary_points=sum(local.points_seen.values()),
        expected_auxiliary_points=sum(local.eligible_counts.get(e,0) for e in engines),
        elapsed_seconds=time.time()-began,
        objective='accepted_J20_first_post' if args.use_sensor_differences else 'metadata_event_only')
    return (args.last_event_local_statistics['main_mse']+
        args.aux_weight*args.last_event_local_statistics['event_local_mse']), None
