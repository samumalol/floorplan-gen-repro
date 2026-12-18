"""House-GAN compatibility metric: graph edit distance (GED) between the input
bubble diagram and the bubble diagram read back from a layout.

Read-back rule = the dataset's own rule (floorplan_dataset_maps.is_adjacent,
threshold 0.03 of the 256px canvas ~ the paper's "< 8 pixels").

Two numbers per layout:
  aligned  - edges that disagree when generated room i is matched to input
             node i (the generator produces exactly one room per input node).
             Exact and cheap; an upper bound on GED.
  ged      - networkx graph_edit_distance with node labels = room types
             (unit costs), capped by --timeout seconds per pair; best found.

Also scores the ground-truth layouts through the same pipeline, which shows the
metric's floor (32x32 mask quantisation makes even real plans score > 0).
"""
import argparse, os, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import networkx as nx


def is_adjacent(a, b, threshold=0.03):  # copied verbatim from floorplan_dataset_maps
    x0, y0, x1, y1 = a
    x2, y2, x3, y3 = b
    h1, h2 = x1 - x0, x3 - x2
    w1, w2 = y1 - y0, y3 - y2
    xc1, xc2 = (x0 + x1) / 2.0, (x2 + x3) / 2.0
    yc1, yc2 = (y0 + y1) / 2.0, (y2 + y3) / 2.0
    dx = np.abs(xc2 - xc1) - (h1 + h2) / 2.0
    dy = np.abs(yc2 - yc1) - (w1 + w2) / 2.0
    return max(dx, dy) < threshold


def graph_from_boxes(types, bbs):
    g = nx.Graph()
    for i, t in enumerate(types):
        g.add_node(i, label=int(t))
    for i in range(len(bbs)):
        for j in range(i + 1, len(bbs)):
            if is_adjacent(bbs[i], bbs[j]):
                g.add_edge(i, j)
    return g


def graph_from_input(types, edges):
    g = nx.Graph()
    for i, t in enumerate(types):
        g.add_node(i, label=int(t))
    g.add_edges_from((int(a), int(c)) for a, m, c in edges if m > 0)
    return g


def _ged(G, H, aligned, timeout, labeled):
    t0 = time.time()
    nm = (lambda a, b: a['label'] == b['label']) if labeled else None
    ged = nx.graph_edit_distance(G, H, node_match=nm, upper_bound=aligned, timeout=timeout)
    if ged is None:  # nothing better than the aligned matching found in time
        ged = aligned
    return ged, time.time() - t0 >= timeout


def score(args):
    types, edges, bbs, timeout = args
    H = graph_from_input(types, edges)
    G = graph_from_boxes(types, bbs)
    aligned = len(set(map(frozenset, G.edges())) ^ set(map(frozenset, H.edges())))
    ged_l, to_l = _ged(G, H, aligned, timeout, labeled=True)
    # the repo's evaluate.py calls optimize_graph_edit_distance(G, H) with no node_match
    ged_u, to_u = _ged(G, H, aligned, timeout, labeled=False)
    return aligned, ged_l, to_l, ged_u, to_u


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--samples', required=True)
    p.add_argument('--n', type=int, default=1000, help='diagrams to score (paper: X=1 layout each)')
    p.add_argument('--timeout', type=float, default=5.0)
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 4))
    opt = p.parse_args()

    d = np.load(opt.samples, allow_pickle=True)  # our own output file
    n = min(opt.n, len(d['types']))
    jobs = {
        'House-GAN (variation 0)': [(d['types'][i], d['edges'][i], d['fake'][i][0], opt.timeout) for i in range(n)],
        'ground truth (same pipeline)': [(d['types'][i], d['edges'][i], d['real'][i], opt.timeout) for i in range(n)],
    }
    with ProcessPoolExecutor(opt.workers) as ex:
        for name, js in jobs.items():
            t0 = time.time()
            res = np.array(list(ex.map(score, js, chunksize=4)), dtype=float)
            al, gl, tl, gu, tu = res.T
            print(f'{name:30s} n={n}  aligned={al.mean():.2f}  '
                  f'GED(room types matched)={gl.mean():.2f} [timeouts {int(tl.sum())}]  '
                  f'GED(types ignored, as repo)={gu.mean():.2f} [timeouts {int(tu.sum())}]  '
                  f'[{time.time()-t0:.0f}s]')
            np.save(opt.samples.replace('.npz', f'_compat_{name.split()[0].lower()}.npy'), res)
