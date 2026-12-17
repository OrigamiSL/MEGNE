import time

import numpy as np
import pandas as pd
import torch

from ..data.access import TARGET
from ..evaluation.metrics import all_metrics
from .data import batch_chunk


def metrics(predictions):
    result = all_metrics(predictions)
    errors = predictions.prediction_egthdm_c-predictions[TARGET]
    work = predictions[["physical_engine_id"]].assign(squared_error=errors**2)
    result["all"]["mse_c2"] = float((errors**2).mean())
    result["all"]["engine_macro_mse_c2"] = float(work.groupby("physical_engine_id").squared_error.mean().mean())
    for name, mask in {
        "startup_le3d": predictions.days_since_initial_observation <= 3,
        "startup_le30d": predictions.days_since_initial_observation <= 30,
    }.items():
        group = predictions[mask]
        error = group.prediction_egthdm_c-group[TARGET]
        result[name] = {"rows": len(group), "mse_c2": float((error**2).mean()) if len(group) else None}
    return result


def groups_for(series, engines, batch_size, seed=None, balanced=False):
    ordered = sorted(engines, key=lambda e: len(series[e].frame))
    if seed is not None:
        rng = np.random.default_rng(seed)
        for start in range(0, len(ordered), batch_size*2):
            section = ordered[start:start+batch_size*2]
            rng.shuffle(section); ordered[start:start+batch_size*2] = section
    if balanced and ordered:
        count = (len(ordered)+batch_size-1)//batch_size
        size, extra = divmod(len(ordered), count)
        groups, start = [], 0
        for index in range(count):
            stop = start+size+int(index < extra)
            groups.append(ordered[start:stop]);start = stop
    else:
        groups = [ordered[i:i+batch_size] for i in range(0, len(ordered), batch_size)]
    if seed is not None:
        rng.shuffle(groups)
    return groups


def reduce_chunk_loss(point_loss, weight, mode, mean_batch_size):
    """Compare legacy group means with a cohort-constant engine denominator."""
    weighted = point_loss*weight
    if mode == 'actual_batch':
        return weighted.mean()
    if mode == 'engine_equal':
        return weighted.sum()/(mean_batch_size*weighted.size(1))
    raise ValueError('Unknown training loss normalization')


def pass_sequences(model, series, engines, scaler, args, optimizer=None, seed=0, objective="mse"):
    training = optimizer is not None
    model.train(training)
    rows, losses, total_weight = [], 0., 0.
    average_length = sum(len(series[e].frame)-1 for e in engines)/len(engines)
    groups = groups_for(series, engines, args.engine_batch, seed if training else None,
                        balanced=training and getattr(args, 'balanced_engine_batches', False))
    mean_batch_size = len(engines)/len(groups)
    normalization = getattr(args, 'loss_normalization', 'actual_batch')
    progress_started, steps = time.time(), 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for group in groups:
            maximum = max(len(series[e].frame) for e in group)
            state = None
            pieces = {e: [] for e in group}
            for offset in range(0, maximum, args.chunk):
                batch = batch_chunk(series, group, offset, args.chunk, args.window)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                if objective == "observation_nll":
                    point_loss = model.observation_loss(batch, args.amp)
                else:
                    (prediction, variance, gain), state, measurement = model(batch, state, args.amp)
                    point_loss = (prediction-batch["target"]).square()
                mask = batch["active"] & (batch["known"] < .5)
                weight = mask*average_length/batch["length"][:, None]
                squared = point_loss
                loss = reduce_chunk_loss(squared, weight, normalization, mean_batch_size)
                if training:
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite state-filter loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                    optimizer.step()
                losses += float((squared.detach()*weight).sum())
                total_weight += float(weight.sum())
                steps += 1
                if training and steps % 50 == 0:
                    print(f"  [{objective}] chunks={steps} weighted_loss={losses/max(total_weight, 1.):.6f} elapsed={time.time()-progress_started:.0f}s", flush=True)
                if state is not None:
                    state = tuple(s.detach() for s in state)
                if not training:
                    for k, engine in enumerate(group):
                        size = min(args.chunk, len(series[engine].frame)-offset)
                        if size > 0:
                            pieces[engine].append(np.column_stack([
                                prediction[k, :size].float().cpu().numpy()*scaler.target_scale+scaler.target_center,
                                measurement[k, :size].float().cpu().numpy()*scaler.target_scale+scaler.target_center,
                                variance[k, :size].float().cpu().numpy()*scaler.target_scale**2,
                                gain[k, :size].float().cpu().numpy(),
                            ]))
            if not training:
                for engine in group:
                    frame = series[engine].frame.copy()
                    out = np.concatenate(pieces[engine])
                    for j, name in enumerate(["prediction_egthdm_c", "sensor_measurement_c", "posterior_variance_c2", "observation_gain"]):
                        frame[name] = out[:, j]
                    frame["effective_history"] = np.minimum(
                        np.arange(len(frame))-series[engine].values["start"].cpu().numpy()+1, args.window)
                    rows.append(frame[frame.is_initial_reference == 0])
    return losses/max(total_weight, 1.), pd.concat(rows, ignore_index=True) if rows else None
