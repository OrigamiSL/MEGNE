"""One-seed, current-fourfold signed-reference baseline trained from scratch."""
from __future__ import annotations

import gc
import csv
import errno
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import pandas as pd
import torch

from .data import (ROOT,ELIGIBLE,configuration,
                   fit_units,windows,scored_metadata,relative_decay_initialization,sobolev_scales,support)
from .model import SignedReferenceRateModel
from sage.training import make_loader,train_epoch,evaluate

from magne.utils import file_hash,save_json


OUT=ROOT/"results/known_wash_reference"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def csv_write(path,frame):
    temporary=path.with_name(path.name+".writing")
    frame.to_csv(temporary,index=False);os.replace(temporary,path)


def score(prediction):
    error=prediction.prediction_egthdm_c-prediction.target_egthdm_c
    engine=prediction.assign(se=error**2,
        ae=error.abs()).groupby("physical_engine_id").agg(mse=("se","mean"),mae=("ae","mean"))
    return dict(rows=len(prediction),engines=int(prediction.physical_engine_id.nunique()),
        mae_c=float(error.abs().mean()),engine_macro_mae_c=float(engine.mae.mean()),
        engine_macro_rmse_c=float(np.sqrt(engine.mse).mean()))


@torch.no_grad()
def evaluated(model,loader,device,scale,metadata,frame):
    _metrics,prediction,_target=evaluate(model,loader,device,scale,metadata)
    result=scored_metadata(metadata,frame)
    result["prediction_egthdm_c"]=prediction
    if not np.isfinite(result.prediction_egthdm_c).all():
        raise FloatingPointError("Nonfinite signed-reference margin")
    return result,result[result.is_initial_reference==0].copy()


def seed_stage(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def units_and_model(frame,train_engines,args,seed):
    seed_stage(seed)
    sensor,clock=fit_units(frame,train_engines)
    arrays=windows(frame,train_engines,sensor,clock,args.window)
    loader=make_loader(arrays[:6],arrays[6],args.batch_size,True,seed,args.device.type=="cuda",
        args.sobolev_gap,args.long_sobolev_gap)
    init=relative_decay_initialization(arrays[:6],relative_time_index=3)
    model=SignedReferenceRateModel(args,relative_decay_init=init).to(args.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=args.weight_decay)
    scales=sobolev_scales(loader.dataset)
    return model,optimizer,sensor,clock,loader,scales
