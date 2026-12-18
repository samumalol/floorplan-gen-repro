"""FID between two image sets given as (dir, id list) pairs, using pytorch-fid's
InceptionV3 (pool3, 2048-d) and Frechet distance. Images are read with PIL and
converted to RGB, as pytorch-fid does for a directory.

usage: python fid_lists.py --ids ids.txt --a DIR_A --b DIR_B [--ext png]
   or: python fid_lists.py --a DIR_A --b DIR_B   (all files present in both)
"""
import argparse, os
import numpy as np
import torch
from PIL import Image
from pytorch_fid.inception import InceptionV3
from pytorch_fid.fid_score import calculate_frechet_distance
import torchvision.transforms.functional as TF

p = argparse.ArgumentParser()
p.add_argument('--a', required=True); p.add_argument('--b', required=True)
p.add_argument('--ids', default=None); p.add_argument('--ext', default='png')
p.add_argument('--ext_b', default=None)
p.add_argument('--ids_b', default=None, help='separate id list for B (e.g. a GT-vs-GT noise floor)')
p.add_argument('--batch', type=int, default=100)
opt = p.parse_args()
ext_b = opt.ext_b or opt.ext

if opt.ids:
    ids = [l.strip() for l in open(opt.ids) if l.strip()]
else:
    ids = sorted({f.rsplit('.', 1)[0] for f in os.listdir(opt.a)} & {f.rsplit('.', 1)[0] for f in os.listdir(opt.b)})
if opt.ids_b:
    ids_b = [l.strip() for l in open(opt.ids_b) if l.strip()]
    ids = [i for i in ids if os.path.exists(f'{opt.a}/{i}.{opt.ext}')]
    ids_b = [i for i in ids_b if os.path.exists(f'{opt.b}/{i}.{ext_b}')]
else:
    ids = [i for i in ids if os.path.exists(f'{opt.a}/{i}.{opt.ext}') and os.path.exists(f'{opt.b}/{i}.{ext_b}')]
    ids_b = ids

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()


def feats(paths):
    out = []
    for s in range(0, len(paths), opt.batch):
        x = torch.stack([TF.to_tensor(Image.open(q).convert('RGB')) for q in paths[s:s + opt.batch]]).to(dev)
        with torch.no_grad():
            out.append(model(x)[0].squeeze(-1).squeeze(-1).cpu().numpy())
    return np.concatenate(out)


fa = feats([f'{opt.a}/{i}.{opt.ext}' for i in ids])
fb = feats([f'{opt.b}/{i}.{ext_b}' for i in ids_b])
fid = calculate_frechet_distance(fa.mean(0), np.cov(fa, rowvar=False), fb.mean(0), np.cov(fb, rowvar=False))
print(f'nA={len(ids)} nB={len(ids_b)}  FID={fid:.3f}  | A={opt.a}  B={opt.b}')
