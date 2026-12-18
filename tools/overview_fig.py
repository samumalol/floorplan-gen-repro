"""Overview figure: one row per reproduced model (input | ground truth | generated samples).

Run from the working directory that holds the third-party repos and runs/ (see the logs),
with the House-GAN venv (numpy, matplotlib, PIL, networkx, torch):
  .venv-housegan/Scripts/python.exe tools/overview_fig.py --out results
"""
import argparse, glob, json, os, pickle, sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.patches import Polygon as MplPoly, Rectangle
from PIL import Image, ImageDraw

R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
p = argparse.ArgumentParser()
p.add_argument('--out', default=os.path.join(R, 'results'))
opt = p.parse_args()
os.makedirs(opt.out, exist_ok=True)
S = 256


def on_white(im):
    im = im.convert('RGBA')
    bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, im).convert('RGB').resize((S, S), Image.NEAREST)


# ---------- House-GAN: diagram 714 from runs/D_full ----------
sys.path.insert(0, os.path.join(R, 'housegan'))
from utils import bb_to_im_fid, ID_COLOR  # noqa: E402
d = np.load(os.path.join(R, 'runs/D_full/samples.npz'), allow_pickle=True)
i = 714
t, e = d['types'][i], d['edges'][i]


def graph_tile(nodes, edges, colors):
    fig = plt.figure(figsize=(2.56, 2.56), dpi=100)
    g = nx.Graph(); g.add_nodes_from(range(len(nodes))); g.add_edges_from(edges)
    nx.draw(g, nx.kamada_kawai_layout(g), node_size=90, width=1.0, node_color=colors,
            edgecolors='black', linewidths=0.5)
    fig.canvas.draw()
    im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]); plt.close(fig)
    return im.resize((S, S))


hg = [graph_tile(t, [(a, c) for a, m, c in e if m > 0], [ID_COLOR[int(x) + 1] for x in t]),
      bb_to_im_fid(d['real'][i][None], t, im_size=S).convert('RGB')] + \
     [bb_to_im_fid(d['fake'][i][k][None], t, im_size=S).convert('RGB') for k in range(3)]

# ---------- House-GAN++: row 3 of runs/hgpp_demo/sheet.png (tiles of 256 + 6px gutter) ----------
sh = Image.open(os.path.join(R, 'runs/hgpp_demo/sheet.png')).convert('RGB')
row = 3
hgpp = [sh.crop((c * 262 + 3, row * 262 + 3, c * 262 + 259, row * 262 + 259)) for c in (0, 1, 2, 3, 4)]

# ---------- MaskPLAN: site 16005 (seed 0, Our II) ----------
site = 16005
mp = [Image.open(os.path.join(R, f'MaskPLAN/Inference/Base_Deep_cross/iteration/partial_input/{site}.jpg')).convert('RGB').resize((S, S)),
      on_white(Image.open(os.path.join(R, f'MaskPLAN/Inference/GroundTruth_cross/raw/{site}.png'))),
      on_white(Image.open(os.path.join(R, f'runs/maskplan_equiv/raw/{site}.png'))),
      on_white(Image.open(os.path.join(R, f'runs/maskplan_equiv/post/{site}.png'))),
      on_white(Image.open(os.path.join(R, f'maskplan_author_samples/Base_Deep_cross/iteration/post/{site}.png')))]

# ---------- Graph2Plan: test plan 24518 ----------
out = pickle.load(open(glob.glob(os.path.join(R, 'Graph2plan/experiment/*/DeepLayout_eval_pretrained/output/*.pkl'))[0], 'rb'))
o = out['24518']
cm = plt.get_cmap('tab20')


def box_tile(objs, boxes):
    im = Image.new('RGB', (S, S), 'white'); dr = ImageDraw.Draw(im, 'RGBA')
    for tt, (x0, y0, x1, y1) in sorted(zip(objs, boxes), key=lambda z: -(z[1][2] - z[1][0]) * (z[1][3] - z[1][1])):
        c = tuple(int(255 * v) for v in cm(int(tt) % 20)[:3])
        dr.rectangle([x0 * S, y0 * S, x1 * S, y1 * S], fill=c + (150,), outline=(0, 0, 0, 255), width=2)
    return im


ras = o['gene_pred'].astype(int)
rgb = (np.array([cm(v % 20)[:3] for v in range(20)]) * 255).astype(np.uint8)[ras]
rgb[ras == 13] = 255
g2p = [box_tile(o['obj'], o['box_gt']), box_tile(o['obj'], o['box_pred']),
       box_tile(o['obj'], o['box_refine']), Image.fromarray(rgb).resize((S, S), Image.NEAREST)]

rows = [('House-GAN', hg, ['bubble diagram', 'ground truth', 'sample 1', 'sample 2', 'sample 3']),
        ('House-GAN++', hgpp, ['bubble diagram', 'ground truth', 'sample 1', 'sample 2', 'sample 3']),
        ('MaskPLAN', mp, ['25% partial input', 'ground truth', 'ours (raw)', 'ours (post)', 'authors\' archive']),
        ('Graph2Plan', g2p, ['GT boxes', 'initial boxes', 'refined boxes', 'raster output'])]
fig, axes = plt.subplots(4, 5, figsize=(10, 8.4))
for r, (name, tiles, labels) in enumerate(rows):
    for c in range(5):
        ax = axes[r, c]; ax.set_xticks([]); ax.set_yticks([])
        if c < len(tiles):
            ax.imshow(tiles[c]); ax.set_title(labels[c], fontsize=9)
        else:
            ax.axis('off')
    axes[r, 0].set_ylabel(name, fontsize=11, fontweight='bold')
plt.tight_layout(h_pad=0.6, w_pad=0.3)
plt.savefig(os.path.join(opt.out, 'overview.png'), dpi=200)
plt.close('all')
print('overview ok')
