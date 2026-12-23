"""Reproduce Extended Data Table 6 from the released MAGNE checkpoints on CPU."""
import argparse
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
EPS = 1e-5  # First temporal block's LayerNorm
HEADS, WIDTH, LENGTH = 4, 32, 10
HEAD_DIM = WIDTH // HEADS


def centred(v):
    mean = sum(v) / WIDTH
    return [x - mean for x in v]


def dot(v, w):
    return sum(x * y for x, y in zip(v, w))


def head_gaps(checkpoint, verify):
    """Check the first content coordinate of each head at a complete zero segment."""
    state = checkpoint['state_dict']
    prefix = 'base.encoder.backbone.'
    embed = state[prefix + 'patch_embedding.convolution.weight'][:, 0, 0, :].double()
    bias = state[prefix + 'patch_embedding.convolution.bias'].double()
    block = prefix + 'blocks.0.'
    gain = state[block + 'time_norm.weight'].double()
    content = state[block + 'time_attention.kernel.content.weight'].double()
    if embed.shape != (WIDTH, LENGTH) or content.shape != (WIDTH, WIDTH):
        raise ValueError('Expected the released 32-dimensional GDNN with length-10 segments')

    # At x=0, z is the centred bias and each u is one centred embedding column.
    # Each derivative has the same positive denominator d_c^(1/4) * s^3.
    # Fractions retain the exact binary values of the stored weights and epsilon.
    z = centred(list(map(Fraction, bias.tolist())))
    cols = [centred(list(map(Fraction, col))) for col in embed.T.tolist()]
    s2 = dot(z, z) / WIDTH + Fraction(EPS)
    gamma = list(map(Fraction, gain.tolist()))
    denominator = HEAD_DIM**0.25 * float(s2)**1.5
    gaps = []
    for h in range(HEADS):
        row = content[h * HEAD_DIM].tolist()
        w = [Fraction(value) * g for value, g in zip(row, gamma)]
        numerators = [s2 * dot(w, u) - dot(w, z) * dot(z, u) / WIDTH for u in cols]
        gap = min(abs(a - b) for a, b in combinations(numerators, 2))
        if gap == 0:
            raise ValueError(f'Coincident positional responses in head {h + 1}')
        gaps.append(float(gap) / denominator)

    if verify:
        def projection(x):
            token = F.layer_norm(embed @ x + bias, (WIDTH,), gain,
                                 state[block + 'time_norm.bias'].double(), EPS)
            return (content @ token)[::HEAD_DIM] / HEAD_DIM**0.25

        jacobian = torch.autograd.functional.jacobian(
            projection, torch.zeros(LENGTH, dtype=torch.float64))
        observed = torch.stack([torch.pdist(row[:, None]).min() for row in jacobian])
        torch.testing.assert_close(observed, torch.tensor(gaps, dtype=torch.float64),
                                   rtol=1e-10, atol=1e-11)
    return gaps


def table6(out, verify=False):
    rows = []
    for fold in range(1, 5):
        row = {'Data split': f'Fold {fold}'}
        for seed in range(2026, 2031):
            path = ROOT / 'data' / 'checkpoints' / f'f{fold}_{seed}.pt'
            ckpt = torch.load(path, map_location='cpu', weights_only=True)
            if (ckpt['fold'], ckpt['seed']) != (fold, seed):
                raise ValueError(f'Unexpected fold or seed in {path}')
            row[f'Seed {seed}'] = min(head_gaps(ckpt, verify))
        rows.append(row)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / 'Table6.csv', index=False)
    print('Table 6: distinct positional responses in 80/80 first-layer heads.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'outputs' / 'paper')
    parser.add_argument('--verify', action='store_true', help='Cross-check gaps with autograd')
    args = parser.parse_args()
    table6(args.out, args.verify)
