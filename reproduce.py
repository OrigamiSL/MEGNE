"""Rebuild all six Extended Data tables, Figs. 1-5 and paper diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bounds import basis, interval_certificate
from positional_response import table6

ROOT = Path(__file__).resolve().parent
D = ROOT/'data'
ID, TIME, Y = 'physical_engine_id', 'observation_datetime', 'target_egthdm_c'
WASH = 'wash_datetime'
NAMES = dict(MAGNE='MAGNE', wasserstein2='Wasserstein', volterra2='Volterra',
             euclidean='Euclidean', manhattan='Manhattan', cosine='Cosine',
             nonstationary='Non-stationary Transformer', timemixer='TimeMixer',
             cfc='CfC', smolk='SMoLK', tphate='T-PHATE', only_d1='D1 only',
             only_d2='D2 only', only_d3='D3 only', no_gdnn='Sensor-free')
ORDERS = {p: ('MAGNE' if p == 4 else f'p_{p}') for p in (0,1,2,4,8,16)}
DAY = pd.Timedelta(days=1)


def verify():
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        want, name = line.split('  ', 1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != want:
            raise ValueError(f'Changed input: {name}')


def inputs():
    obs = pd.read_csv(D/'observations.csv', parse_dates=[TIME,WASH])
    washes = pd.read_csv(D/'wash_events.csv', parse_dates=[WASH])
    assert (len(obs),len(washes),obs[ID].nunique(),obs.installation_id.nunique(),
            obs.aircraft_id.nunique()) == (33459,412,46,48,16)
    obs['gap'] = obs.groupby(ID)[TIME].diff()/DAY
    assert (obs.gap.fillna(0)>=0).all()
    assert obs.groupby(ID).is_initial_reference.sum().eq(1).all()
    obs['fold'] = 0
    for f in range(1,5):
        s = json.loads((D/f'splits/fold_{f}.json').read_text())
        ids = s['fit'] + s['validation'] + s['test']
        assert set(ids)==set(obs[ID]) and len(ids)==46
        test = obs[ID].isin(s['test'])
        assert obs.loc[test,'fold'].eq(0).all()
        obs.loc[test,'fold'] = f
        fit = obs[obs[ID].isin(s['fit'])]
        for axis,col,q in [('observation_gap','gap',[.5,.9]), ('installation_age','days_since_install',[.25,.75])]:
            thresholds = fit[col].quantile(q).values
            obs.loc[test,axis] = np.searchsorted(thresholds,obs.loc[test,col],side='right')
    assert (obs.fold>0).all()
    limits = obs.groupby(ID)[TIME].agg(['min','max'])
    linked = washes.join(limits,on=ID)
    observed = linked[linked[WASH].between(linked['min'],linked['max'])]
    intervals = observed.sort_values(WASH).groupby(ID)[WASH].diff().dropna()/DAY
    print('Interwash days (minimum, median, % over 30):',intervals.min(),intervals.median(),100*intervals.gt(30).mean())
    return obs, washes


def geometry(path):
    pairs = pd.read_csv(path)
    if 'scope' in pairs:
        pairs = pairs.query("scope == 'all_sensor'")
    assert len(pairs)==9600 and pairs[ID].nunique()==46
    assert np.allclose(pairs.distance, pairs.D1+pairs.D2+pairs.D3, atol=1e-10, rtol=0)
    metrics = ['distance','w2_squared_mean_sensor','volterra2_feature_lift_std_ordered','D1','D2','D3']
    by_engine = pairs.groupby([ID,'transformed_sensor','family'])[metrics].mean().groupby([ID,'family']).mean()
    rows = []
    for control in ('location','scale','marginal_shape_rank_preserved','nonlinear_trend_sign_same_marginal'):
        x = by_engine.xs(control,level='family')
        row = dict(channel='Overall',control=control,engines=len(x))
        for k in metrics:
            row[k+'_mean'], row[k+'_sd'] = x[k].mean(), x[k].std()
        rows.append(row)
    return pd.DataFrame(rows)


def scenarios(d,w):
    w = w.sort_values([ID,WASH]).copy()
    w['prior_days'] = w.groupby(ID)[WASH].diff()/DAY
    keys = ['installation_id',WASH]
    age = (d[TIME]-d[WASH])/DAY
    used = d.groupby(keys).wash_events_since_previous.transform('max').gt(0)
    prior = d[keys].merge(w[keys+['prior_days']],on=keys,how='left',validate='many_to_one').prior_days
    repeated = used & prior.gt(0) & prior.le(30) & age.ge(0) & age.lt(7)
    last = age.groupby([d[k] for k in keys]).shift()
    resume = used & d.delta_days_since_previous.ge(7) & last.between(0,7) & age.le(14)
    t = d[TIME].where(resume).groupby([d[k] for k in keys]).transform('min')
    gap = d[TIME].ge(t) & d[TIME].lt(t+3*DAY)
    print('Order scenarios (points, events, engines):',[(int(m.sum()),len(d.loc[m,keys].drop_duplicates()),d.loc[m,ID].nunique()) for m in (gap,repeated)])
    return gap, repeated


def performance(d, folder, out):
    members, models, errors, detail = [], [], {}, []
    for name in dict.fromkeys([*NAMES,*ORDERS.values()]):
        with np.load(folder/(name+'.npz'), allow_pickle=False) as pred:
            runs = ['ensemble']+[f'seed_{s}' for s in range(2026,2031)]
            assert all(pred[k].shape==(len(d),) and np.isfinite(pred[k]).all() for k in runs)
            d[name] = pred['ensemble']
            err = (d[name]-d[Y]).abs()
            errors[name] = err
            for f in range(1,5):
                detail.append([name,f,err[d.fold.eq(f)].mean()])
            if name not in NAMES:
                continue
            single = []
            for seed in range(2026,2031):
                e = (pred[f'seed_{seed}']-d[Y]).abs()
                single.append(e.mean())
                members.append([name,NAMES[name],seed,e.mean(),e.groupby(d[ID]).mean().mean()])
            models.append([name,NAMES[name],np.mean(single),np.std(single,ddof=1),err.mean(),err.groupby(d[ID]).mean().mean()])
    pd.DataFrame(detail,columns=['variant','fold','mae_c']).to_csv(out/'folds.csv',index=False)
    errors = pd.DataFrame(errors)
    engines = errors.groupby(d[ID]).mean()
    engines.to_csv(out/'engines.csv')
    diff = engines.MAGNE-engines.wasserstein2
    print('Fig. 3b | MAGNE MAE strictly below marginal W2 MAE:',(diff<0).sum(),'of',len(diff),'engines')
    print('Additional comparison with 0.1 C tolerance | lower / comparable / higher:',(diff<-.1).sum(),(diff.abs()<=.1).sum(),(diff>.1).sum())
    print('Engine medians:',engines.iloc[:,:4].median().to_dict(), 'Non-stationary:',engines.nonstationary.median())
    models = pd.DataFrame(models,columns='variant model single_seed_mean_mae_c single_seed_sd_mae_c overall_mae_c engine_balanced_mean_mae_c'.split())
    members = pd.DataFrame(members,columns='variant model seed overall_mae_c engine_balanced_mean_mae_c'.split())
    return models,members,errors,engines


def strata(d,err):
    rows = []
    for axis,labels in [('observation_gap',['below_FIT_q50','FIT_q50_to_q90','at_or_above_FIT_q90']),
                        ('installation_age',['below_FIT_q25','FIT_q25_to_q75','at_or_above_FIT_q75'])]:
        for i,label in enumerate(labels):
            e = err[d[axis].eq(i)]
            rows.append([axis,label,e.mean(),e.groupby(d[ID]).mean().mean()])
    return pd.DataFrame(rows,columns=['axis','stratum','overall_mae_c','engine_balanced_mean_mae_c'])


def recovery(d,err):
    rows = []
    for wash in [False,True]:
        mask = d.gap.ge(7) & d.groupby(ID).cumcount(ascending=False).ge(19)
        if wash:
            mask &= d.wash_events_since_previous.gt(0)
        ix = np.flatnonzero(mask)
        assert (d[ID].values[ix]==d[ID].values[ix+19]).all()
        for name,start,end in [('first',0,1),('2_to_5',1,5),('6_to_10',5,10),('11_to_20',10,20)]:
            e = err.values[ix[:,None]+np.arange(start,end)]
            rows.append(['long_gap_at_least_7d'+('_with_recorded_wash' if wash else ''),name,len(ix),
                         d.loc[ix,ID].nunique(),e.mean(1).mean()])
    return pd.DataFrame(rows,columns=['scenario','stage','events','engines','mae_c'])


def compression(obs):
    parts, bounds = [], []
    for f in range(1,5):
        params = json.loads((D/f'compression/f{f}.json').read_text())
        a, rho = params['center_per_day'],params['radius_per_day']
        events = pd.read_csv(D/f'compression/f{f}_event.csv',parse_dates=[WASH])
        initial = pd.read_csv(D/f'compression/f{f}_initial.csv').set_index('engine')
        cols = [f'kappa_{j}_c' for j in range(16)]
        for e,g in obs[obs.fold.eq(f)].groupby(ID):
            ev = events[events.engine.eq(e)]
            t0 = g[TIME].iloc[0]
            days = ((g[TIME]-t0)/DAY).values
            when = ((ev[WASH]-t0)/DAY).values
            k = ev[cols].values
            k0 = initial.loc[e,cols].values.astype(float)
            u = days[:,None]-when
            z = (basis(np.maximum(u,0),a,rho,16)*(u>=0)[...,None]*k[None]).sum(1)+basis(days,a,rho,16)*k0
            parts.append(np.abs(z[1:,::-1].cumsum(axis=1)[:,::-1]))
            _,_,b = interval_certificate(days,when,k,k0,a,rho)
            bounds.append(b[:,4:].sum(1).max())
    values = np.vstack(parts)
    assert len(values)==33413
    means = np.r_[values.mean(0)[1:],0.]
    print('Analytic p=3,4,8:',means[[2,3,7]], 'p=4 certificate:',max(bounds))
    assert np.isclose(max(bounds),.15254855,atol=1e-7)
    assert np.flatnonzero(means<.01)[0]+1==4
    return pd.DataFrame(dict(order=range(1,17),mean_c=means))


def case(d,source,out):
    ref = pd.read_csv(source,parse_dates=[TIME])
    g = ref.merge(d[[ID,TIME,Y,'MAGNE','gap',WASH]],on=[ID,TIME],validate='one_to_one')
    assert len(g)==723
    rows = []
    for name,mask in [('first',g.installation_rank.eq(1)),('second',g.installation_rank.eq(2)),
                      ('wash',g.wash),('reinstallation',g.reinstallation)]:
        v = g[mask]
        rows.append([name,len(v),*(np.abs(v[c]-v[Y]).mean() for c in ('MAGNE','prediction_egthdm_c_reference'))])
    metrics = pd.DataFrame(rows,columns=['window','points','MAGNE','reference'])
    print(metrics.to_string(index=False))
    back = g[g.installation_rank.eq(2)].head(3)
    print('Reinstallation gap and errors:',back.gap.iloc[0], (back.MAGNE-back[Y]).abs().values)
    metrics.to_csv(out/'case_metrics.csv',index=False)
    g.to_csv(out/'case.csv',index=False)
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--predictions',type=Path,default=D/'predictions')
    ap.add_argument('--reference',type=Path,default=D/'case/reference.csv')
    ap.add_argument('--pairs',type=Path,default=D/'controls/pairs.csv.gz')
    ap.add_argument('--out',type=Path,default=ROOT/'outputs/paper')
    ap.add_argument('--verify',action='store_true',help='Check data hashes and full-precision table entries')
    args = ap.parse_args()
    if args.verify:
        verify()
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    obs,w = inputs()
    d = obs[obs.is_initial_reference.eq(0)].reset_index(drop=True)
    t1 = geometry(args.pairs)
    t2,members,errors,engines = performance(d,args.predictions,out)
    gap,repeat = scenarios(d,w)
    t3 = pd.DataFrame([[p,n,errors[n].mean(),errors.loc[gap,n].mean(),errors.loc[repeat,n].mean()]
                       for p,n in ORDERS.items()],columns=['order_p','variant','overall_mae_c','observation_gap_mae_c','repeated_washes_mae_c'])
    t4,t5 = strata(d,errors.MAGNE),recovery(d,errors.MAGNE)
    tables = [t1,t2,t3,t4,t5]
    d['gap_window'],d['repeated_window'] = gap,repeat
    d[[ID,TIME,'fold',Y,'gap_window','repeated_window',*errors.columns]].to_csv(out/'scored.csv.gz',index=False)
    for i,(tab,source) in enumerate(zip(tables+[members],['Extended_Data_Table1','model_comparison','response_order',
                                      'operational_strata','gap_recovery','model_comparison_member']),1):
        tab.to_csv(out/(f'Table{i}.csv' if i<=5 else 'members.csv'),index=False)
        if args.verify:
            pd.testing.assert_frame_equal(tab,pd.read_csv(D/'expected'/f'{source}_values.csv'),
                                          check_dtype=False,rtol=0,atol=1e-10)
    table6(out, verify=args.verify)
    c = compression(obs)
    c.to_csv(out/'truncation.csv',index=False)
    g = case(d,args.reference,out)
    from figures import render
    render(out,D,obs,w,d,engines,tables,c,g)
    print('Done:',out)


if __name__ == '__main__':
    main()

