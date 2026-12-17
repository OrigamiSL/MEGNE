"""Five-channel controls on the SAME 96 preselected physical windows.

CPU=1, frozen first-layer GDNN geometry only; no target reading or training.
Windows are never replenished after channel eligibility filtering.
"""
from __future__ import annotations
import argparse,json,os,sys
from pathlib import Path
from hashlib import sha256
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import numpy as np
import pandas as pd
import torch
from .runner import Pair, standardize
CHANNELS=('ZT49','ZPCN12','ZPCN25','ZPHSF','ZPHSR')
def make_pairs(real,channel):
    """Original factor strengths; zero even fluctuation is kept as zero."""
    x=np.asarray(real,dtype=np.float64);v=x[channel];mu=float(v.mean());sd=float(v.std())
    pairs=[Pair('identity',0.,x.copy(),x.copy(),{})]
    for shift in (.5,1.):
        y=x.copy();y[channel]=v+shift*sd;pairs.append(Pair('location',shift,x.copy(),y,{}))
    for ratio in (.5,1.5):
        y=x.copy();y[channel]=mu+ratio*(v-mu);pairs.append(Pair('scale',ratio,x.copy(),y,{}))
    for power in (.5,2.):
        z=standardize(v);y=x.copy();y[channel]=mu+sd*standardize(np.sign(z)*np.abs(z)**power)
        pairs.append(Pair('marginal_shape_rank_preserved',power,x.copy(),y,{}))
    t=(2*np.arange(10,dtype=np.float64)-9)/9;f=t+t**3;f/=np.sqrt(np.mean(f*f))
    e=(v+v[::-1])/2
    zero_even=bool(np.ptp(e)==0)
    e=np.zeros_like(e)if zero_even else standardize(e)
    assert np.array_equal(e,e[::-1])and np.array_equal(f,-f[::-1])
    for alpha in (.25,.5,.75,1.):
        a=x.copy();a[channel]=mu+sd*(alpha*f+np.sqrt(1-alpha**2)*e)
        b=a.copy();b[channel]=a[channel,::-1].copy()
        direct=mu+sd*(-alpha*f+np.sqrt(1-alpha**2)*e)
        assert np.allclose(b[channel],direct,rtol=0,atol=64*np.finfo(float).eps*max(1,abs(mu),sd))
        assert np.array_equal(np.sort(a,axis=-1),np.sort(b,axis=-1))
        pairs.append(Pair('nonlinear_trend_sign_same_marginal',alpha,a,b,{'exact_equal_empirical_marginals':True,'zero_even_fluctuation':zero_even}))
    z=standardize(v);y=x.copy();y[channel]=mu+sd+1.5*sd*standardize(np.sign(z)*np.abs(z)**2)
    pairs.append(Pair('location_scale_shape',1.,x.copy(),y,{}))
    a=next(p.x for p in pairs if p.family=='nonlinear_trend_sign_same_marginal'and p.strength==.75).copy()
    z=standardize(a[channel,::-1]);b=a.copy();b[channel]=mu+sd+1.5*sd*standardize(np.sign(z)*np.abs(z)**2)
    pairs.append(Pair('location_scale_shape_trend',1.,a,b,{}))
    return pairs,zero_even

def verify_source(row,groups,scaler):
    g=groups[str(row.installation_id)];start=int(row.row_start);g=g.iloc[start:start+10]
    assert len(g)==10 and str(g.physical_engine_id.iloc[0])==str(row.physical_engine_id)
    assert g.observation_index.astype(int).tolist()==json.loads(row.observation_indices)
    assert str(g.observation_datetime.iloc[0])==str(row.datetime_start)and str(g.observation_datetime.iloc[-1])==str(row.datetime_end)
    return scaler.sensors(g).T.astype(np.float64),float(g.days_since_install.iloc[-1]/scaler.age_scale)

def eligibility(real,channel):
    if not np.isfinite(real).all():return None,False,'nonfinite_source_sensor',None
    if np.any(np.abs(real)>10):return None,False,'source_outside_shared_QC_domain',float(np.max(np.abs(real)))
    if np.ptp(real[channel])==0:return None,False,'zero_local_channel_variance',float(np.max(np.abs(real)))
    pairs,zero_even=make_pairs(real,channel)
    maximum=max(float(max(np.max(np.abs(p.x)),np.max(np.abs(p.y))))for p in pairs)
    if not all(np.isfinite(p.x).all()and np.isfinite(p.y).all()for p in pairs):return None,zero_even,'nonfinite_controlled_transform',None
    if maximum>10:return None,zero_even,'controlled_transform_outside_shared_QC_domain',maximum
    return pairs,zero_even,'eligible',maximum
