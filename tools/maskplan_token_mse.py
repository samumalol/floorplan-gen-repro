"""Token-level proxy for MaskPLAN's mse_T: compare room-type count vectors
(types 1..7) of the generated token sequence with the ground truth.

The paper vectorises the *rendered image* (not tokens), and does not release
that code, so this is only a proxy; it is exact for "did the model produce the
right room programme", which is what mse_T measures.
"""
import sys
import numpy as np

repo = sys.argv[1]
D = np.load(f'{repo}/Processed_data/RPLAN_input_cross.npz')
T_gt = D[D.files[0]]


def counts(seq):
    seq = list(seq[1:])                                  # drop [start]
    seq = seq[:seq.index(8)] if 8 in seq else seq        # up to [end]
    return np.array([seq.count(t) for t in range(1, 8)], dtype=float)


for run in sys.argv[2:]:
    tok = np.load(f'{run}/tokens.npz')
    pred = np.stack([counts(list(map(int, s))) for s in tok['In_T']])
    gt = np.stack([counts(list(map(int, T_gt[i]))) for i in tok['site']])
    mse = ((pred - gt) ** 2).mean(1)
    exact = (pred == gt).all(1).mean()
    print(f'{run:28s} n={len(mse)}  mse_T(proxy)={mse.mean():.5f}  exact room programme={exact:.1%}  '
          f'rooms pred/gt={pred.sum(1).mean():.2f}/{gt.sum(1).mean():.2f}')
