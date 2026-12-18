"""Batched version of MaskPLAN/Inference/MaskPLAN_Inference_iterate_cross_Deep.py.

Why: the released script calls the ~1B-parameter model once per token per
site (batch size 1), ~200 ms each on CPU -> hours for 1000 sites. Here the
same autoregressive loop runs on B sites at once. Each site's row of the batch
sees exactly the inputs the original script would give it (dropout is off and
BatchNorm uses moving statistics at inference), and the per-row update rules
(including the original's `continue` conditions and index arithmetic) are kept
verbatim, so outputs match the original up to float rounding.

The partial-input sampling consumes np.random in the same order as the original
(site by site), so with the same --seed the same tokens are revealed.

Rendering + post-processing (raw/ and post/ images) is copied verbatim from the
original script.

Run from anywhere; --repo points at the MaskPLAN checkout.
"""
import argparse, os, sys, time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--repo', default=str(Path(__file__).resolve().parents[1] / 'MaskPLAN'))
p.add_argument('--ckpt', required=True, help='prefix, e.g. .../All_Base_Deep_cross/All')
p.add_argument('--model', default='Base')
p.add_argument('--test_cases', type=int, default=1000)
p.add_argument('--par_T', type=float, default=0.25)
p.add_argument('--par_L', type=float, default=0.25)
p.add_argument('--par_A', type=float, default=0.25)
p.add_argument('--par_S', type=float, default=0.25)
p.add_argument('--par_R', type=float, default=0.25)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--skip_idx', type=int, default=1)
p.add_argument('--batch', type=int, default=32)
p.add_argument('--out', required=True)
args = p.parse_args()

REPO_ROOT = Path(args.repo).resolve()
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import tensorflow as tf
import cv2
from tensorflow.keras.models import load_model
from shapely.geometry import Polygon, MultiPolygon, Point, LinearRing, MultiPoint, LineString
from shapely.ops import unary_union

from Inference.decode_function import *  # noqa: F401,F403  (draw_approx_hull_polygon, align_target)
from Inference.inference_utils import (largest_contour, largest_polygon, load_boundary_points,
                                       sample_partial_indices, set_random_seed)
from utils import mask_ada, check_room_shape
from MaskPLAN.MaskPLAN_BaseAll_crossDeep import *  # noqa: F401,F403  (MASKPLAN, VectorQuantizer)

list_len = 10; type_dimen = 10; sqe_len = 10; code = 25; code_dimen = 64
room_order = [2, 3, 5, 6, 4, 7, 1]
T_list = [[255,255,255,255],[255,255,0,255],[255,0,255,255],[0,255,255,255],
          [0,0,255,255],[255,0,0,255],[0,255,0,255],[127,127,255,255],[127,255,127,255]]
dimen_L = dimen_R = code
skip_idx = args.skip_idx

frontD = np.load(REPO_ROOT / 'Processed_data/RPLAN_frontdoor.npy')
bound = np.load(REPO_ROOT / 'Processed_data/RPLAN_B.npy')
Testset_ids = np.load(REPO_ROOT / 'Processed_data/Test_set.npy')
Input_data = np.load(REPO_ROOT / 'Processed_data/RPLAN_input_cross.npz')
fi = Input_data.files
T_in, L_in, A_in, S_in, R_in = (Input_data[fi[i]] for i in range(5))

set_random_seed(args.seed, tf)
out = Path(args.out)
for d in ('raw', 'post'):
    (out / d).mkdir(parents=True, exist_ok=True)

cfg = {'Tiny': (600, 2048, 8, 4, 4), 'Base': (800, 3072, 16, 4, 6), 'Large': (1000, 4096, 24, 8, 8)}[args.model]
MaskPLAN = MASKPLAN(*cfg)
MaskPLAN.load_weights(args.ckpt).expect_partial()
VQ_decoder = load_model(str(REPO_ROOT / 'VQ_Pretrained/mix_5564/vqvae_de/decoder.keras'))
VQ_value = np.load(REPO_ROOT / 'VQ_Pretrained/mix_5564/vqvae_q/quantizer.npy')
quantizer = VectorQuantizer(code_dimen, code_dimen)
quantizer.embeddings = tf.Variable(initial_value=VQ_value, trainable=False, name="embeddings_vqvae_R")


def init_site(site_id):
    """reset() + partial_input() from the original, for one site (same RNG order)."""
    s = {'site': int(site_id)}
    s['bound'] = bound[site_id].reshape((25,))
    s['fd'] = frontD[site_id].reshape((2,))
    M = {'T': np.zeros(list_len), 'L': np.zeros((list_len, dimen_L)), 'A': np.zeros((list_len, list_len - 2)),
         'S': np.zeros(list_len), 'R': np.zeros((list_len, dimen_R))}
    src = {'T': T_in, 'L': L_in, 'A': A_in, 'S': S_in, 'R': R_in}
    for k in M:
        M[k][:skip_idx] = src[k][site_id, :skip_idx]
    valid = (T_in[site_id] == type_dimen - 2).argmax(axis=0) - 1
    for k, ratio in (('T', args.par_T), ('L', args.par_L), ('S', args.par_S), ('R', args.par_R)):
        idx = sample_partial_indices(valid, ratio)
        M[k][idx] = src[k][site_id, idx]
    M['A'] = mask_ada(np.random.choice(valid, round(valid * args.par_A), replace=False), list_len, A_in[site_id]).astype(float)
    s['M'] = M
    s['In'] = {k: v.copy() for k, v in M.items()}
    s['num_room'] = list_len - 2
    return s


def predict(batch, head):
    X = [np.stack([s['M'][k] for s in batch]) for k in 'TLASR'] + \
        [np.stack([s['bound'] for s in batch]), np.stack([s['fd'] for s in batch])] + \
        [np.stack([s['In'][k] for s in batch]) for k in 'TLASR']
    return MaskPLAN.predict(X, verbose=0, batch_size=len(batch))[head]


def run_tokens(batch):
    """The original token loop, with the per-site `continue` tests applied row-wise."""
    for k in range(int(list_len * 5 - 1)):
        if 0 <= k < list_len - 1:                                    # Type
            act = [s for s in batch if s['In']['T'][k + 1] == 0]
            if act:
                pred = predict(act, 0)
                for s, pr in zip(act, pred):
                    s['In']['T'][k + 1] = np.argmax(pr[k, :])
                    if s['In']['T'][k + 1] == type_dimen - 2:
                        s['num_room'] = k
        elif list_len - 1 + 1 <= k < list_len * 2 - 1:                # Ada (no skip in original)
            pred = predict(batch, 1)
            for s, pr in zip(batch, pred):
                s['In']['A'][k - list_len + 1] = np.argmax(pr[k - list_len, :, :], axis=-1)
        elif list_len * 2 - 1 + 1 <= k < list_len * 3 - 1:            # Loc
            act = [s for s in batch if not (s['In']['L'][k - list_len * 2 + 1] != np.zeros(code)).any()]
            if act:
                pred = predict(act, 2)
                for s, pr in zip(act, pred):
                    s['In']['L'][k - list_len * 2 + 1] = np.argmax(pr[k - list_len * 2, :, :], axis=-1)
        elif list_len * 3 - 1 + 1 <= k < list_len * 4 - 1:            # Size
            act = [s for s in batch if s['In']['S'][k - list_len * 3 + 1] == 0]
            if act:
                pred = predict(act, 3)
                for s, pr in zip(act, pred):
                    s['In']['S'][k - list_len * 3 + 1] = np.argmax(pr[k - list_len * 3, :])
        elif list_len * 4 - 1 + 1 <= k:                                # Region
            act = [s for s in batch if not (s['In']['R'][k - list_len * 4 + 1] != np.zeros(code)).any()]
            if act:
                pred = predict(act, 4)
                for s, pr in zip(act, pred):
                    s['In']['R'][k - list_len * 4 + 1] = np.argmax(pr[k - list_len * 4, :, :], axis=-1)


def render(s):
    """Verbatim from the original inference_interation(), after the token loop."""
    site_id = s['site']; In_T = s['In']['T'][None]; In_R = s['In']['R'][None]; num_room = s['num_room']
    pts = []; types = []; unioned_rooms = None
    boundary_pt = load_boundary_points(REPO_ROOT / 'parsed_img/img_room_sqe/0' / ('%d.png' % site_id))
    boundary_line = LinearRing(boundary_pt)
    boundary_outside = Polygon([[0,0],[0,127],[127,127],[127,0]]).difference(Polygon(boundary_line))
    reconstructed = np.zeros((128,128,4))
    cv2.fillPoly(reconstructed, [np.array(boundary_line.buffer(2).exterior.coords[:-1])[:,np.newaxis,:].astype(np.int32)], color=[255]*4)
    cv2.fillPoly(reconstructed, [np.array(boundary_line.coords[:-1])[:,np.newaxis,:].astype(np.int32)], color=[0]*4)
    reconst_post = reconstructed.copy()

    priors = In_R[0,1:-1].copy().reshape((list_len-2,code))
    priors_ohe = tf.one_hot(priors.astype("int32"), code_dimen).numpy()
    quantized = tf.matmul(priors_ohe.astype("float32"), quantizer.embeddings, transpose_b=True)
    quantized = tf.reshape(quantized, (-1, *((5,5,code_dimen))))
    generated_samples = VQ_decoder.predict(quantized, verbose=0).reshape((list_len-2,128,128,4))

    for i in range(num_room):
        predicted = generated_samples[i,:,:,:]*255
        cond2 = ((predicted[:,:,0]>240)&(predicted[:,:,1]>240)&(predicted[:,:,2]>240))
        imgray2 = cond2*np.ones((128,128),dtype=np.uint8)*255
        _, thresh2 = cv2.threshold(imgray2, 127, 255, 0)
        contours2, _ = cv2.findContours(thresh2, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        img2,pt2 = draw_approx_hull_polygon(np.zeros((128,128,4), dtype=np.uint8), contours2, T_list[int(In_T[0,i+1])])
        reconstructed += img2
        contour = largest_contour(pt2)
        if contour is not None:
            points = np.squeeze(contour)
            pts.append(points)
            types.append(In_T[0,i+1])

    living = Polygon([[0,0],[0,1],[1,0]])
    for m in room_order:
        if m in types:
            indexs = np.where(np.array(types)==m)[0].tolist()
            for n in indexs:
                if pts[n].ndim>1 and pts[n].shape[0]>2:
                    roompt = MultiPoint(pts[n])
                    rectan = roompt.envelope
                    coords = np.array(rectan.exterior.coords[:-1])
                    coords = check_room_shape(coords)
                    if unioned_rooms:
                        unioned_lines = []
                        if unioned_rooms.geom_type == 'MultiPolygon':
                            for g in unioned_rooms.geoms:
                                unioned_lines.append(g.exterior)
                        else:
                            unioned_lines = [unioned_rooms.exterior]
                        for t in range(4):
                            pt1,pt2 = coords[t],coords[(t+1)%4]
                            for unioned_line in unioned_lines:
                                pt1,pt2 = align_target(pt1,pt2,unioned_line,5)
                            pt1,pt2 = align_target(pt1,pt2,boundary_line,10)
                            coords[t],coords[(t+1)%4] = pt1,pt2
                        room = Polygon(coords).envelope.difference(unioned_rooms)
                        room = room.difference(boundary_outside)
                        room = largest_polygon(room)
                        if room is None:
                            continue
                        if room.area > 0.1:
                            unioned_rooms = unary_union([unioned_rooms, room])
                            cv2.fillPoly(reconst_post, [np.array(room.exterior.coords[:-1])[:,np.newaxis,:].astype(np.int32)], T_list[int(types[n])])
                            if int(types[n]) == 1: living = room
                    else:
                        for t in range(4):
                            pt1,pt2 = coords[t],coords[(t+1)%4]
                            pt1,pt2 = align_target(pt1,pt2,boundary_line,10)
                            coords[t],coords[(t+1)%4] = pt1,pt2
                        unioned_rooms = Polygon(coords).envelope.difference(boundary_outside)
                        unioned_rooms = largest_polygon(unioned_rooms)
                        if unioned_rooms is None:
                            continue
                        coorners = np.array(unioned_rooms.exterior.coords[:-1])
                        if coorners.ndim>1 and coorners.shape[0]>2:
                            cv2.fillPoly(reconst_post, [coorners[:,np.newaxis,:].astype(np.int32)], T_list[int(types[n])])

    boundary_poly = Polygon(boundary_line)
    rest = boundary_poly if unioned_rooms is None else boundary_poly.difference(unioned_rooms)
    if rest.geom_type == 'MultiPolygon':
        for geo in rest.geoms:
            if geo.area > 3:
                scaled = geo.buffer(3)
                if scaled.intersects(living): cv2.fillPoly(reconst_post, [np.array(geo.exterior.coords[:-1])[:,np.newaxis,:].astype(np.int32)], T_list[1])
                else: cv2.fillPoly(reconst_post, [np.array(geo.exterior.coords[:-1])[:,np.newaxis,:].astype(np.int32)], T_list[7])
    else:
        if rest.area > 3:
            scaled = rest.buffer(3)
            if scaled.intersects(living): cv2.fillPoly(reconst_post, [np.array(rest.exterior.coords[:-1])[:,np.newaxis,:].astype(np.int32)], T_list[1])
            else: cv2.fillPoly(reconst_post, [np.array(rest.exterior.coords[:-1])[:,np.newaxis,:].astype(np.int32)], T_list[7])

    cv2.imwrite(str(out / 'raw' / ('%d.png' % site_id)), reconstructed)
    cv2.imwrite(str(out / 'post' / ('%d.png' % site_id)), reconst_post)


sites = Testset_ids[:args.test_cases]
states = [init_site(s) for s in sites]          # RNG consumed in original order
tok = {k: [] for k in 'TLASR'}
t0 = time.time()
for b in range(0, len(states), args.batch):
    batch = states[b:b + args.batch]
    run_tokens(batch)
    for s in batch:
        render(s)
    done = b + len(batch)
    print(f'{done}/{len(states)} sites  {(time.time() - t0) / done:.2f}s/site', flush=True)

np.savez_compressed(out / 'tokens.npz', site=np.array([s['site'] for s in states]),
                    num_room=np.array([s['num_room'] for s in states]),
                    **{f'In_{k}': np.stack([s['In'][k] for s in states]) for k in 'TLASR'},
                    **{f'M_{k}': np.stack([s['M'][k] for s in states]) for k in 'TLASR'})
print('done ->', out)
