"""Train the 20 study configurations or replay the selected MAGNE weights."""
import argparse
import copy
import random
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from magne.data.dataset import load_observations
from scripts.experiments.five_seed_validation_benchmark.factory import get_spec, VARIANTS, SEEDS
from scripts.experiments.five_seed_validation_benchmark.ensemble import ensemble_pass, KEY
from scripts.experiments.final_validation_benchmark.training import pass_sequences
from scripts.experiments.J_sensor_differences.common import restore
from scripts.experiments.J_sensor_differences.training import pass_sequences as main_pass
from scripts.experiments.statistical_difference_geometry import model as stats
from scripts.experiments.statistical_difference_geometry.objective import EventLocalObjective

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
MODELS = ('MAGNE',) + VARIANTS
STATS = ('wasserstein2', 'only_d1')
PRED = 'prediction_egthdm_c'
TARGET = 'target_egthdm_c'


def spec_for(name):
    if name in STATS:
        return stats.get_spec(name)
    if name == 'MAGNE':
        # Use the native order-four constructor and the J20 objective.
        return replace(get_spec('p_8'), variant=name, modes=4)
    return get_spec(name)


def init(spec, frame, washes, split, seed, device):
    a = spec.settings(seed, split['fold'], device)
    a.epochs, a.patience, a.minimum_mse_epochs = 20, 5, 5
    a.engine_batch, a.chunk, a.window = 8, 64, 200
    a.learning_rate, a.weight_decay = 3e-4, 1e-4
    a.balanced_engine_batches, a.loss_normalization = False, 'actual_batch'
    a.amp = torch.device(device).type == 'cuda'
    a.geometry_variant = getattr(a, 'geometry_variant', spec.variant)
    active = frame[frame.physical_engine_id.isin(split['fit'] + split['validation'])]
    model, scaler, *_ = spec.setup(active, washes, split, a)
    return model, scaler, a


def run_pass(spec, *args):
    if spec.variant == 'MAGNE':
        return main_pass(*args)
    return pass_sequences(*args, batcher=spec.batch_chunk,
                          auxiliary_class=EventLocalObjective if spec.variant in STATS else None)


def fit(spec, frame, washes, split, seed, device):
    model, scaler, a = init(spec, frame, washes, split, seed, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.learning_rate, weight_decay=a.weight_decay)
    train, val = [spec.series_for(frame[frame.physical_engine_id.isin(split[k])], washes, scaler, a.device)
                  for k in ('fit', 'validation')]
    best, stale, frozen, chosen = np.inf, 0, False, None
    log = []
    for epoch in range(1, a.epochs + 1):
        warmup = epoch <= a.observation_warmup
        loss, _ = run_pass(spec, model, train, split['fit'], scaler, a, optimizer,
                           seed + 101 + epoch, 'observation_nll' if warmup else 'mse')
        py_state, np_state = random.getstate(), np.random.get_state()
        with torch.no_grad(), torch.random.fork_rng(devices=[a.device] if a.amp else []):
            _, pred = run_pass(spec, model, val, split['validation'], scaler, a)
        random.setstate(py_state)
        np.random.set_state(np_state)
        mse = (pred[PRED] - pred[TARGET]).pow(2).groupby(pred.physical_engine_id).mean().mean()
        if not np.isfinite(mse):
            raise FloatingPointError('Invalid validation score')
        if not warmup and not frozen:
            if mse < best:
                best, stale, chosen = mse, 0, epoch
                weights = copy.deepcopy(model.state_dict())
            else:
                stale += 1
            frozen = stale >= a.patience and epoch - a.observation_warmup >= a.minimum_mse_epochs
        log.append(dict(epoch=epoch, validation_mse=mse, selected=chosen, closed=frozen))
        print(spec.variant, split['fold'], seed, epoch, loss, mse, chosen, flush=True)
    model.load_state_dict(weights)
    return model.eval(), scaler, a, log


def predict(spec, frame, washes, split, device, folder, replay):
    test = frame[frame.physical_engine_id.isin(split['test'])]
    expected = test[test.is_initial_reference.eq(0)].copy()
    result = expected[KEY].copy()
    members, scalers, settings = [], [], []
    for seed in SEEDS:
        if replay:
            model, scaler, checkpoint = restore(DATA/f"checkpoints/f{split['fold']}_{seed}.pt", device)
            assert checkpoint['split'] == split
            a = spec.settings(seed, split['fold'], device)
            a.amp = torch.device(device).type == 'cuda'
        else:
            model, scaler, a, log = fit(spec, frame, washes, split, seed, device)
            pd.DataFrame(log).to_csv(folder/f'selection_{seed}.csv', index=False)
            torch.save(model.state_dict(), folder/f'seed_{seed}.pt')
        series = spec.series_for(test, washes, scaler, a.device)
        with torch.no_grad():
            _, pred = run_pass(spec, model, series, split['test'], scaler, a)
        result = result.merge(pred[KEY+[PRED]].rename(columns={PRED:f'seed_{seed}'}),
                              on=KEY, how='left', validate='one_to_one')
        members.append(model)
        scalers.append(scaler)
        settings.append(dict(seed=seed, inference_settings=dict(amp=a.amp)))
    with torch.no_grad():
        pred = ensemble_pass(members, scalers, settings, test, washes, expected, device, spec=spec)
    result = result.merge(pred[KEY+[PRED]].rename(columns={PRED:'ensemble'}), on=KEY,
                          how='left', validate='one_to_one')
    assert not result.isna().any().any()
    result.to_csv(folder/'estimates.csv.gz', index=False)
    print(spec.variant, 'fold', split['fold'], 'MAE', np.abs(result.ensemble.values-expected[TARGET].values).mean())


def combine(name, frame, root):
    folders = [root/name/f'fold_{f}/estimates.csv.gz' for f in range(1,5)]
    if not all(p.exists() for p in folders):
        return
    est = pd.concat([pd.read_csv(p, parse_dates=['observation_datetime']) for p in folders])
    rows = frame[frame.is_initial_reference.eq(0)]
    joined = rows[KEY].merge(est, on=KEY, how='left', validate='one_to_one')
    assert not joined.isna().any().any() and len(joined) == len(est) == 33413
    np.savez_compressed(root/f'{name}.npz', **{c:joined[c].values for c in est if c not in KEY})
    print(name, 'overall MAE', np.abs(joined.ensemble.values-rows[TARGET].values).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['check','replay','fit'])
    parser.add_argument('--models', choices=MODELS, nargs='+')
    parser.add_argument('--folds', type=int, choices=range(1,5), nargs='+', default=[1,2,3,4])
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    frame = load_observations(DATA/'observations.csv')
    washes = pd.read_csv(DATA/'wash_events.csv', parse_dates=['wash_datetime'])
    root = args.out or ROOT/'outputs'/args.mode
    for name in args.models or (['MAGNE'] if args.mode == 'replay' else MODELS):
        if args.mode == 'replay' and name != 'MAGNE':
            parser.error('The released weights cover MAGNE only')
        spec = spec_for(name)
        for fold in args.folds:
            split = json.loads((DATA/f'splits/fold_{fold}.json').read_text())
            folder = root/name/f'fold_{fold}'
            if args.mode == 'check':
                model, scaler, a = init(spec, frame, washes, split, SEEDS[0], args.device)
                e = split['fit'][0]
                series = spec.series_for(frame[frame.physical_engine_id.eq(e)], washes, scaler, a.device)
                batch = spec.batch_chunk(series,[e],0,8,200)
                with torch.no_grad():
                    model.eval()
                    model(batch, amp=a.amp)
                print(name, fold, sum(p.numel() for p in model.parameters()), flush=True)
            elif not (folder/'estimates.csv.gz').exists():
                folder.mkdir(parents=True, exist_ok=True)
                predict(spec, frame, washes, split, args.device, folder, args.mode=='replay')
        if args.mode != 'check':
            combine(name, frame, root)


if __name__ == '__main__':
    main()

