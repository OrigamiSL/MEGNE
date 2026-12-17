"""CLI for end-to-end MAGNE training with engine-disjoint evaluation."""
import argparse
from pathlib import Path


def parser():
    root=Path(__file__).resolve().parents[2]
    p=argparse.ArgumentParser(description='Current full-cycle EGT-margin estimator')
    p.add_argument('--csv',type=Path,default=root/'data/observations.csv')
    p.add_argument('--washes',type=Path,default=root/'data/wash_events.csv')
    p.add_argument('--split',type=Path,default=root/'data/splits/fold_1.json')
    p.add_argument('--output',type=Path,default=root/'results/model_joint_observation')
    p.add_argument('--stage',choices=['all','selection','refit'],default='all')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--amp',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--patience',type=int,default=5)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--cpu-threads',type=int,default=2)
    p.set_defaults(engine_batch=8,chunk=64,window=200,learning_rate=3e-4,
        weight_decay=1e-4,observation_warmup=5,minimum_mse_epochs=5,geometry_beta=.5)
    return p
