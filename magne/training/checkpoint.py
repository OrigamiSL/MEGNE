"""Atomic epoch checkpoints; these functions never draw random numbers."""
import os
from pathlib import Path
import random

import numpy as np
import torch


def atomic_torch_save(value, path):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+".writing")
    with temporary.open("wb") as handle:
        torch.save(value,handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def training_state(model, optimizer):
    return {"model":model.state_dict(),"optimizer":optimizer.state_dict(),
        "python_rng":random.getstate(),"numpy_rng":np.random.get_state(),
        "torch_rng":torch.get_rng_state(),
        "cuda_rng":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_training(value,model,optimizer):
    model.load_state_dict(value["model"],strict=True)
    optimizer.load_state_dict(value["optimizer"])
    random.setstate(value["python_rng"])
    np.random.set_state(value["numpy_rng"])
    torch.set_rng_state(value["torch_rng"].cpu())
    if value["cuda_rng"] is not None:
        torch.cuda.set_rng_state_all([v.cpu() for v in value["cuda_rng"]])
