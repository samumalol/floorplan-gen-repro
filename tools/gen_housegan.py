"""House-GAN reproduction: run the released generator on held-out bubble diagrams.

Mirrors the original repo's compute_FID.py / variation_*_suppl.py logic
(same dataset loader, same mask->bbox, same FID rasterizer), but:
  - takes paths as arguments instead of the authors' hard-coded server paths
  - batches diagrams for speed (the generator's message passing uses global
    node indices, so batching is equivalent to batch_size=1)
  - fixed seeds, and saves raw boxes so metrics can be recomputed offline

Outputs (in --out):
  real/*.jpg, fake/*.jpg   299x299 rasterized layouts for FID (1 real + N fake per diagram)
  samples.npz              node types, input edges, real boxes, generated boxes
  sheet.png                visual sheet: bubble diagram | ground truth | variations
"""
import argparse, os, sys, random

import numpy as np
import torch
import torchvision.transforms as transforms
from tqdm import tqdm

p = argparse.ArgumentParser()
p.add_argument('--repo', default=os.path.join(os.path.dirname(__file__), '..', 'housegan'))
p.add_argument('--data_dir', required=True, help='folder containing train_data.npy')
p.add_argument('--ckpt', required=True)
p.add_argument('--target_set', default='D')
p.add_argument('--n_var', type=int, default=10)
p.add_argument('--batch', type=int, default=64)
p.add_argument('--max_diagrams', type=int, default=5000)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--out', required=True)
p.add_argument('--sheet_rows', type=int, default=8)
opt = p.parse_args()

sys.path.insert(0, os.path.abspath(opt.repo))
from floorplan_dataset_maps import FloorplanGraphDataset, floorplan_collate_fn  # noqa: E402
from models import Generator  # noqa: E402
from utils import mask_to_bb, bb_to_im_fid, ID_COLOR  # noqa: E402

random.seed(opt.seed); np.random.seed(opt.seed); torch.manual_seed(opt.seed)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

G = Generator()
G.load_state_dict(torch.load(opt.ckpt, map_location='cpu', weights_only=True))
G.to(dev).eval()

ds = FloorplanGraphDataset(opt.data_dir, transforms.Normalize(mean=[0.5], std=[0.5]),
                           target_set=opt.target_set, split='eval')
ds.subgraphs = ds.subgraphs[:opt.max_diagrams]
loader = torch.utils.data.DataLoader(ds, batch_size=opt.batch, shuffle=False,
                                     collate_fn=floorplan_collate_fn)

os.makedirs(f'{opt.out}/real', exist_ok=True)
os.makedirs(f'{opt.out}/fake', exist_ok=True)

rec_types, rec_edges, rec_real, rec_fake = [], [], [], []
i_real = i_fake = 0
for mks, nds, eds, nd2s, ed2s in tqdm(loader, desc='generate'):
    nds_d, eds_d = nds.to(dev), eds.to(dev)
    types = np.where(nds.numpy() == 1)[-1]           # 0..9 (room class - 1)
    real_bbs = np.array([mask_to_bb(m) for m in mks.numpy()], dtype=np.float32) / 32.0
    fakes = []
    for k in range(opt.n_var):
        z = torch.randn(mks.shape[0], 128, device=dev)
        with torch.no_grad():
            gm = G(z, nds_d, eds_d).cpu().numpy()
        fakes.append(np.array([mask_to_bb(m) for m in gm], dtype=np.float32) / 32.0)
    fakes = np.stack(fakes)                           # (n_var, n_nodes, 4)

    # split the batch back into diagrams
    n2s = nd2s.numpy(); e2s = ed2s.numpy(); E = eds.numpy()
    for b in range(n2s.max() + 1):
        idx = np.where(n2s == b)[0]
        off = idx[0]
        e = E[e2s == b].copy(); e[:, 0] -= off; e[:, 2] -= off
        rec_types.append(types[idx]); rec_edges.append(e)
        rec_real.append(real_bbs[idx]); rec_fake.append(fakes[:, idx])
        bb_to_im_fid(real_bbs[idx][None], types[idx]).save(f'{opt.out}/real/{i_real}.jpg'); i_real += 1
        for k in range(opt.n_var):
            bb_to_im_fid(fakes[k, idx][None], types[idx]).save(f'{opt.out}/fake/{i_fake}.jpg'); i_fake += 1

def objarr(xs):  # ragged list -> 1-D object array (np.array would try to broadcast)
    a = np.empty(len(xs), dtype=object)
    for i, x in enumerate(xs):
        a[i] = x
    return a

np.savez_compressed(f'{opt.out}/samples.npz', types=objarr(rec_types), edges=objarr(rec_edges),
                    real=objarr(rec_real), fake=objarr(rec_fake))
print(f'diagrams={len(rec_types)} real_imgs={i_real} fake_imgs={i_fake}')

# ---- visual sheet -------------------------------------------------------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
from PIL import Image

n_show = min(4, opt.n_var)
rows = opt.sheet_rows
fig, axes = plt.subplots(rows, 2 + n_show, figsize=(2.2 * (2 + n_show), 2.2 * rows))
names = ['living', 'kitchen', 'bedroom', 'bath', 'missing', 'closet', 'balcony', 'corridor', 'dining', 'laundry']
pick = np.linspace(0, len(rec_types) - 1, rows).astype(int)
for r, d in enumerate(pick):
    t, e = rec_types[d], rec_edges[d]
    g = nx.Graph(); g.add_nodes_from(range(len(t)))
    g.add_edges_from([(a, c) for a, m, c in e if m > 0])
    pos = nx.kamada_kawai_layout(g)
    ax = axes[r, 0]
    nx.draw(g, pos, ax=ax, node_size=140, width=1.2,
            node_color=[ID_COLOR[int(x) + 1] for x in t], edgecolors='black', linewidths=0.6)
    ax.set_title(f'#{d}  {len(t)} rooms', fontsize=8)
    ims = [bb_to_im_fid(rec_real[d][None], t, im_size=256)] + \
          [bb_to_im_fid(rec_fake[d][k][None], t, im_size=256) for k in range(n_show)]
    for c, im in enumerate(ims):
        ax = axes[r, c + 1]; ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        if r == 0:
            ax.set_title('ground truth' if c == 0 else f'House-GAN #{c}', fontsize=9)
for ax in axes[:, 0]:
    ax.set_axis_off()
handles = [plt.Line2D([], [], marker='s', ls='', color=ID_COLOR[i + 1], markeredgecolor='k', label=n)
           for i, n in enumerate(names) if n != 'missing']
fig.legend(handles=handles, loc='lower center', ncol=9, fontsize=8, frameon=False)
plt.tight_layout(rect=(0, 0.03, 1, 1))
plt.savefig(f'{opt.out}/sheet.png', dpi=110)
print('sheet ->', f'{opt.out}/sheet.png')
