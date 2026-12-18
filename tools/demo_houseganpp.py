"""House-GAN++ smoke test: the repo's test.py procedure on the bundled sample JSONs.

Same steps as houseganpp/test.py (init from all-empty masks, then 10 refinement
rounds that fix room types incrementally in sorted type order), plus:
  - local paths instead of the authors' list file
  - several variations per bubble diagram, and the ground truth alongside
  - networkx kamada_kawai layout instead of graphviz (no Graphviz on Windows)
"""
import argparse, glob, os, sys

import numpy as np
import torch
import torchvision.transforms as transforms
import networkx as nx
import PIL.Image
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument('--repo', default=os.path.join(os.path.dirname(__file__), '..', 'houseganpp'))
p.add_argument('--json_glob', default=None)
p.add_argument('--ckpt', default=None)
p.add_argument('--n_var', type=int, default=4)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--out', required=True)
opt = p.parse_args()

repo = os.path.abspath(opt.repo)
sys.path.insert(0, repo)
if not hasattr(PIL.Image, 'ANTIALIAS'):          # removed in Pillow 10
    PIL.Image.ANTIALIAS = PIL.Image.LANCZOS
nx.nx_agraph.graphviz_layout = lambda G, prog=None: nx.kamada_kawai_layout(G)

from dataset.floorplan_dataset_maps_functional_high_res import FloorplanGraphDataset, floorplan_collate_fn  # noqa
from models.models import Generator  # noqa
from misc.utils import _init_input, draw_masks, draw_graph  # noqa

torch.manual_seed(opt.seed); np.random.seed(opt.seed)
out = os.path.abspath(opt.out)
os.makedirs(os.path.join(out, 'dump'), exist_ok=True)

files = sorted(glob.glob(opt.json_glob or os.path.join(repo, 'data', 'json', '*.json')))
list_path = os.path.join(out, 'list.txt')
with open(list_path, 'w') as f:
    f.write(''.join(os.path.abspath(x) + '\n' for x in files))

G = Generator()
G.load_state_dict(torch.load(opt.ckpt or os.path.join(repo, 'checkpoints', 'pretrained.pth'),
                             map_location='cpu', weights_only=True), strict=True)
G = G.cuda().eval()

ds = FloorplanGraphDataset(list_path, transforms.Normalize(mean=[0.5], std=[0.5]), split='test')
loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, collate_fn=floorplan_collate_fn)


def infer(graph, state):
    z, m_in, nds, eds = _init_input(graph, state)
    with torch.no_grad():
        return G(z.cuda(), m_in.cuda(), nds.cuda(), eds.cuda()).cpu().numpy()


def generate(graph, real_nodes):
    """test.py: one pass from scratch, then fix types incrementally for 10 rounds."""
    masks = infer(graph, {'masks': None, 'fixed_nodes': []})
    types = sorted(set(real_nodes))
    for k in range(10):
        sel = types[:k + 1]
        fixed = np.concatenate([np.where(real_nodes == t)[0] for t in sel])
        masks = infer(graph, {'masks': masks, 'fixed_nodes': fixed})
    return masks


os.chdir(out)  # draw_graph writes ./dump/_true_graph.jpg
rows = []
for i, (mks, nds, eds, _, _) in enumerate(loader):
    real_nodes = np.where(nds.numpy() == 1)[-1]
    graph = [nds, eds]
    _, g_im = draw_graph([real_nodes, eds.numpy()])
    tiles = [g_im.convert('RGB').resize((256, 256)),
             draw_masks(mks.numpy().copy(), real_nodes).convert('RGB')]
    for k in range(opt.n_var):
        m = generate(graph, real_nodes)
        tiles.append(draw_masks(m.copy(), real_nodes).convert('RGB'))
        np.save(os.path.join(out, f'masks_{i}_{k}.npy'), m)
    rows.append(tiles)
    print(f'sample {i}: {os.path.basename(files[i])}  rooms+doors={len(real_nodes)}')

W = 256 + 6
sheet = Image.new('RGB', (W * len(rows[0]), W * len(rows)), 'white')
for r, tiles in enumerate(rows):
    for c, t in enumerate(tiles):
        sheet.paste(t, (c * W + 3, r * W + 3))
sheet.save(os.path.join(out, 'sheet.png'))
print('cols: bubble diagram | ground truth | variations ->', os.path.join(out, 'sheet.png'))
