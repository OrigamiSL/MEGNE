"""Re-evaluate the four Figure 2 controls with all 20 final MAGNE weights.

The 96 original physical windows and control definitions are unchanged.
Frozen CPU evaluation only; no labels, optimization, or new window selection.
"""
from pathlib import Path
import os
import sys
import json
import hashlib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import pandas as pd
import torch
from scripts.experiments.geometry_mechanism_validation.runner import SENSORS, restore, evaluate_pair, comparators
from scripts.experiments.geometry_mechanism_validation.multi_sensor import CHANNELS, verify_source, eligibility

OUT = ROOT / 'outputs/geometry'
PROBES = {'location': 1., 'scale': 1.5, 'marginal_shape_rank_preserved': 2.,
          'nonlinear_trend_sign_same_marginal': .75}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cases = [dict(fold=f,seed=s,checkpoint=ROOT/f'data/checkpoints/f{f}_{s}.pt')
             for f in range(1,5) for s in range(2026,2031)]
    cohort_path = ROOT/'data/controls/segments.csv'
    cohort = pd.read_csv(cohort_path, dtype={'physical_engine_id': str}).drop_duplicates('source_id').drop(columns=['seed'], errors='ignore')
    assert len(cohort) == 96 and cohort.physical_engine_id.nunique() == 46
    csv_path = ROOT/'data/observations.csv'
    columns = ['physical_engine_id', 'installation_id', 'observation_index', 'observation_datetime', 'days_since_install']
    frame = pd.read_csv(csv_path, usecols=columns + SENSORS, dtype={'physical_engine_id': str})
    groups = {str(i): g.sort_values('observation_datetime').reset_index(drop=True)
              for i, g in frame.groupby('installation_id', sort=False)}
    OUT.mkdir(parents=True, exist_ok=True)
    records, checks, model_checks = [], [], []
    for index, case in enumerate(cases):
        checkpoint = Path(case['checkpoint'])
        fingerprint = digest(checkpoint)

        model, scaler, saved = restore(checkpoint, 'cpu')
        model = model.double().eval()
        bb = model.base.encoder.backbone
        assert bb.temporal_patch_size == 10 and saved['parameters'] == 49807
        selected = cohort[cohort.fold.eq(case['fold'])]
        assert set(selected.physical_engine_id.astype(str)) <= set(map(str, saved['split']['test']))
        maximum_error = 0.
        for _, source in selected.iterrows():
            real, age = verify_source(source, groups, scaler)
            for channel_name in CHANNELS:
                channel = SENSORS.index(channel_name)
                pairs, zero_even, reason, maximum = eligibility(real, channel)
                common = dict(seed=case['seed'], fold=case['fold'], source_id=source.source_id,
                              physical_engine_id=str(source.physical_engine_id), transformed_sensor=channel_name)
                checks.append(dict(**common, eligible=reason == 'eligible', reason=reason,
                                   zero_even_fluctuation=zero_even, maximum_absolute_controlled_input=maximum))
                if pairs is None:
                    continue
                for pair in pairs:
                    if pair.family not in PROBES or pair.strength != PROBES[pair.family]:
                        continue
                    cmp = comparators(pair)
                    if pair.family == 'nonlinear_trend_sign_same_marginal':
                        assert cmp['empirical_marginals_bitwise_equal'] and cmp['w2_squared_mean_sensor'] == 0
                    raw, error, diagonal = evaluate_pair(bb, pair, age)
                    maximum_error = max(maximum_error, error, diagonal)
                    values = {k: v.detach().cpu().numpy()[0] for k, v in raw['time_attention_1'].items()}
                    for scope, which in [('all_sensor', np.arange(10)), ('transformed_sensor', np.array([channel]))]:
                        records.append(dict(**common, family=pair.family, strength=pair.strength,
                                            scope=scope, **cmp,
                                            **{k: float(v[which].mean()) for k, v in values.items()}))
        assert digest(checkpoint) == fingerprint and not torch.cuda.is_initialized()
        model_checks.append(dict(seed=case['seed'], fold=case['fold'], checkpoint=str(checkpoint),
                                 checkpoint_sha256=fingerprint, source_windows=len(selected),
                                 maximum_decomposition_or_self_error=maximum_error))
        (OUT / 'status.json').write_text(json.dumps(dict(completed_models=index + 1, total_models=20)), encoding='utf-8')
        print(json.dumps(dict(model=index + 1, seed=case['seed'], fold=case['fold'], source_windows=len(selected))), flush=True)
        del model
    data = pd.DataFrame(records)
    numeric = ['D1', 'D2', 'D3', 'distance', 'w2_squared_mean_sensor', 'volterra2_feature_lift_std_ordered']
    # Each physical engine is equally weighted after averaging its repeated windows,
    # seed models and changed channels. Preserve all pair-level results for replay.
    engine_model = data.groupby(['seed', 'fold', 'physical_engine_id', 'transformed_sensor', 'family', 'strength', 'scope'], sort=False)[numeric].mean().reset_index()
    engine_channel = engine_model.groupby(['physical_engine_id', 'transformed_sensor', 'family', 'strength', 'scope'], sort=False)[numeric].mean().reset_index()
    within = engine_channel.groupby(['physical_engine_id', 'family', 'strength', 'scope'], sort=False)[numeric].mean().reset_index()
    combined = within.groupby(['family', 'strength', 'scope'], sort=False)[numeric].agg(['mean', 'std', 'min', 'median', 'max'])
    combined.columns = ['_'.join(c) for c in combined.columns]
    combined = combined.reset_index()
    data.to_csv(OUT / 'all_pair_summaries.csv', index=False)
    within.to_csv(OUT / 'engine_summary.csv', index=False)
    combined.to_csv(OUT / 'combined_engine_balanced_summary.csv', index=False)
    pd.DataFrame(checks).to_csv(OUT / 'eligibility.csv', index=False)
    cohort.to_csv(OUT / 'source_cohort.csv', index=False)
    accounting = {name: dict(pairs=int(len(g)), engines=int(g.physical_engine_id.nunique()),
                            physical_windows=int(g.source_id.nunique()), seed_models=int(g.seed.nunique()))
                  for name, g in data[data.scope.eq('all_sensor')].groupby('family')}
    meta = dict(complete=True, final_model_weights=True, checkpoint_count=20, seeds=list(range(2026, 2031)),
                original_physical_windows=96, physical_engines=46, channels=list(CHANNELS),
                controls=PROBES, accounting=accounting, model_checks=model_checks,
                source_csv=str(csv_path), source_csv_sha256=digest(csv_path),
                original_cohort_path=str(cohort_path), original_cohort_sha256=digest(cohort_path),
                CPU_threads=1, training=False, target_values_read=False, GPU=False,
                aggregation='Within-engine mean across original windows, fixed seed models and transformed channels; then equal-engine mean',
                comparison='First frozen temporal-attention kernel, exact same original four controls',
                all_pair_summaries_sha256=digest(OUT / 'all_pair_summaries.csv'))
    (OUT / 'provenance.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(combined[combined.scope.eq('all_sensor')][['family'] + [f'{k}_mean' for k in numeric]].to_json(orient='records'), flush=True)


if __name__ == '__main__':
    main()
