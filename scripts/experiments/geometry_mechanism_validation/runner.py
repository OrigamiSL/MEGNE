"""CPU-only representation experiment on frozen final GDNN geometry.

No EGT labels, optimizer, fitting, attention-score perturbation or model edits.
Pair and comparator routines for final_geometry_controls.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
import numpy as np
import pandas as pd
import torch
from magne.data.access import SENSORS
from magne.models.gdnn.gdnn_geometry import QuantileStatistics
from magne.ablations.distances.volterra import volterra_distance
from scripts.experiments.J_sensor_differences.common import restore

@dataclass
class Source:
    source_id:str
    physical_engine_id:str
    installation_id:str
    row_start:int
    observation_indices:list
    datetime_start:str
    datetime_end:str
    fixed_installation_age:float

@dataclass
class Pair:
    family:str
    strength:float
    x:np.ndarray
    y:np.ndarray
    constraints:dict

def standardize(z):
    z=np.asarray(z,dtype=np.float64)
    centered=z-z.mean(-1,keepdims=True)
    scale=np.sqrt(np.mean(centered**2,axis=-1,keepdims=True))
    return centered/np.where(scale>0,scale,1.)

def combine_independent_tokens(tokens):
    # Two [sensor,1,hidden] encodings -> a two-patch comparison; there is no
    # causal-history mismatch between the left and right representations.
    assert tokens.shape[0]==2 and tokens.shape[2]==1
    return tokens.permute(2,1,0,3).contiguous()

def decomposition(kernel,tokens,age,patches):
    valid=torch.ones((1,2),dtype=torch.bool)
    _,d=kernel(tokens,age,valid,patches,diagnostics=True)
    n=d['norm'];r=d['r'];npair=n[...,0]*n[...,1]
    s=patches.sigma_inner[:,0,1][:,None,None]
    theta=2*(patches.sigma_inner[:,0,1]-patches.quantile_inner[:,0,1])[:,None,None]
    d1=d['moment'][...,0,1].expand_as(npair)
    d2=theta/npair
    condition=(1/n[...,0]-1/n[...,1]).square()+(r[...,0,:]/n[...,0,None]-r[...,1,:]/n[...,1,None]).square().sum(-1)
    d3=s*condition
    full=d['distance'][...,0,1]
    error=float((full-(d1+d2+d3)).abs().max())
    diag=float(torch.diagonal(d['distance'],dim1=-2,dim2=-1).abs().max())
    tolerance=1e-9 if tokens.dtype==torch.float64 else 3e-4
    if error>tolerance or diag>tolerance:raise AssertionError((error,diag))
    return {'D1':d1,'D2':d2,'D3':d3,'distance':full,
            'kernel_similarity':torch.exp(-kernel.beta*full),
            'geometry_score':-kernel.beta*full,
            'numerical_self_distance':torch.diagonal(d['distance'],dim1=-2,dim2=-1).amax(-1)},error,diag

@torch.inference_mode()
def evaluate_pair(backbone,pair,fixed_age):
    dtype=next(backbone.parameters()).dtype
    sequence=torch.as_tensor(np.stack([pair.x,pair.y]),dtype=dtype)
    valid=torch.ones((2,10),dtype=torch.bool)
    backbone.patch_embedding.valid=valid
    tokens=backbone.patch_embedding(sequence[:,None]).permute(0,2,3,1)
    # The parameter-free helper changes only extraction stride for two COMPLETE
    # patches. It uses the same quantile grid, epsilon and mean/sigma definitions.
    qs=QuantileStatistics(10,10,backbone.quantile_statistics.epsilon)
    paired=qs(torch.cat([sequence[0],sequence[1]],-1)[None],torch.ones((1,20),dtype=torch.bool))
    paired_age=torch.full((1,2),fixed_age,dtype=dtype)
    block=backbone.blocks[0]
    raw,error,diagonal=decomposition(block.time_attention.kernel,
        combine_independent_tokens(block.time_norm(tokens)),paired_age,paired)
    return {'time_attention_1':raw},error,diagonal

def comparators(pair):
    x=torch.as_tensor(pair.x,dtype=torch.float64);y=torch.as_tensor(pair.y,dtype=torch.float64)
    ordered_mse=float((x-y).square().mean())
    w2=float((x.sort(-1).values-y.sort(-1).values).square().mean())
    z=torch.as_tensor(np.stack([standardize(pair.x),standardize(pair.y)]),dtype=torch.float64)
    vv=volterra_distance(z[0,:,None,:],z[1,:,None,:])
    return {'w2_squared_mean_sensor':w2,'raw_ordered_squared_euclidean':ordered_mse,
        'volterra2_feature_lift_std_ordered':float(vv.mean()),
        'standardized_ordered_squared_euclidean':float((z[0]-z[1]).square().mean()),
        'empirical_marginals_bitwise_equal':bool(np.array_equal(np.sort(pair.x,axis=-1),np.sort(pair.y,axis=-1))),
        'mean_max_difference':float(np.max(np.abs(pair.x.mean(-1)-pair.y.mean(-1)))),
        'population_sd_max_difference':float(np.max(np.abs(pair.x.std(-1)-pair.y.std(-1))))}
