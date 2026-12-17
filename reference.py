"""Fig. 5 only. Refit both versions of the known-reference comparator."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.evaluation.legacy_noguard_train.training import units_and_model, score, evaluated
from scripts.evaluation.legacy_noguard_train.data import configuration, windows
from sage.training import make_loader, train_epoch

ROOT = Path(__file__).resolve().parent
D = ROOT/'data'
K = ['physical_engine_id','observation_datetime']


def run(label,device,check):
    a = configuration(device)
    a.seed, a.device = 2026,torch.device(device)
    split = json.loads((D/'splits/fold_4.json').read_text())
    frame = pd.read_csv(D/f'case/{label}.csv.gz', float_precision='round_trip')
    for col in frame.filter(like='datetime'):
        frame[col] = pd.to_datetime(frame[col])
    assert len(frame)==33459 and 'E006' in split['test']
    seed = a.seed+303

    def compare(engines):
        arrays = windows(frame,engines,sensor,clock,a.window)
        loader = make_loader(arrays[:6],arrays[6],a.batch_size,False,seed,a.device.type=='cuda')
        all_rows,scored = evaluated(model,loader,a.device,sensor.target_scale,arrays[6],frame)
        if label=='restart':
            flagged = all_rows.merge(frame[K+['score_eligible']],on=K,validate='one_to_one')
            scored = flagged[flagged.score_eligible]
        return all_rows,score(scored)['engine_macro_rmse_c']

    model,opt,sensor,clock,train,scales = units_and_model(frame,split['fit'],a,seed)
    if check:
        y,metric = compare(['E006'])
        assert len(y)==724 and np.isfinite(metric)
        print(label, 'forward check OK', len(y))
        return
    best,stale,chosen = np.inf,0,None
    for epoch in range(1,a.epochs+1):
        train_epoch(model,train,opt,a.device,scales)
        _,value = compare(split['validation'])
        if value < best-1e-8:
            best,chosen,stale = value,epoch,0
        else:
            stale += 1
        print(label,epoch,'validation',value,'selected',chosen,flush=True)
        if stale>=a.patience:
            break
    model,opt,sensor,clock,train,scales = units_and_model(frame,split['outer_train'],a,seed+50000)
    for epoch in range(chosen):
        train_epoch(model,train,opt,a.device,scales)
        print(label,'refit',epoch+1,'/',chosen,flush=True)
    pts,_ = compare(['E006'])
    return pts[K+['prediction_egthdm_c']].rename(columns={'prediction_egthdm_c':label})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    curves = [run(name,args.device,args.check) for name in ['original','restart']]
    if args.check:
        return
    out = ROOT/'outputs/reference'
    out.mkdir(parents=True,exist_ok=True)
    ref = pd.read_csv(D/'case/reference.csv',parse_dates=[K[1]]).drop(columns='prediction_egthdm_c_reference')
    for x in curves:
        ref = ref.merge(x,on=K,how='left',validate='one_to_one')
    assert ref.restart_x.sum()==101 and len(ref)==723
    ref['prediction_egthdm_c_reference'] = np.where(ref.restart_x,ref.restart_y,ref.original)
    assert ref.prediction_egthdm_c_reference.notna().all()
    ref.rename(columns={'restart_x':'restart','restart_y':'restart_prediction'}).to_csv(out/'reference.csv',index=False)


if __name__=='__main__':
    main()

