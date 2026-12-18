# Floor-plan generation: reproduction results

Re-running published learning-based floor-plan generators from their public code and released weights, changing the original code as little as possible, to see which reported numbers hold up (Fall 2026).

![Outputs of the four reproduced models](results/overview.png)

*One row per model (columns: input, ground truth, generated). House-GAN's boxes overlap and sometimes lose rooms; House-GAN++ adds doors and non-rectangular rooms; MaskPLAN's clean-up step turns masks into rectangles; Graph2Plan's refinement tightens the boxes.*

## Results

Paper's numbers vs. mine, using the authors' released models and test sets. FID compares generated plans with real ones and graph edit distance (GED) counts the edits between the generated and the input room graph (lower is better for both); IoU is box overlap with the real plan (higher is better).

| Paper | Metric | Paper's | Mine | Matches? |
|---|---|---|---|---|
| House-GAN | FID (10–12 rooms) | 11.6 | **11.73** | yes |
| | GED (10–12 rooms) | 3.9 | 5.8–6.6 | no; 8.7% of rooms vanish |
| House-GAN++ | FID / GED (8 rooms) | 32.9 / 3.9 | — | runs; test set needs RPLAN |
| MaskPLAN | FID with outline only / 25% / full input | 4.18 / 1.74 / 0.14 | 25.9 / 12.2 / 7.7 | order yes, values no |
| Graph2Plan | room-box IoU before / after refinement | 0.54 / 0.66 | 0.55 / 0.57 | first yes, second no |

What stood out:

- **Only some numbers can be reproduced.** For each of House-GAN, MaskPLAN and Graph2Plan, one main number matched the paper and another did not.
- **The released models and metrics don't always match the papers.** House-GAN releases a 500k-iteration model while its script expects 200k, and Graph2Plan only releases the model behind its online demo. Some evaluation scripts were never released, so how metrics such as GED are computed had to be worked out. MaskPLAN's reported FIDs (1.74, 0.14) are lower than the FID between two random sets of real plans (5.2), so they cannot be the standard FID; MaskPLAN's README setting for "Our III" also does not fix the room count.
- **Old code needs work on new hardware.** The papers used 2019–2021 software that does not run on current GPUs, and MaskPLAN's 1-billion-parameter model had to run on CPU.

## Analysis

### House-GAN: FID matches, GED does not

- **The evaluation pipeline is not the cause.** The filtered training data has exactly 117,587 plans, and the five room-count groups (7,393 / 28,170 / 42,635 / 30,625 / 8,764) match the paper's Table 1. Real plans passed through the same rasterize-and-read-back pipeline score a GED of 0.28, so quantization adds little error. Relaxing the per-pair GED timeout from 15 s to 60 s changes the result by at most 0.2.
- **Vanishing rooms drive the gap.** 8.7% of generated room masks are empty, and 57% of plans lose at least one room (0% for real plans). Plans that keep all their rooms score a GED of 5.3–6.0; plans that lose a room score 7.4–8.9. Generated room boxes overlap over 37% of the plan area, against 20% for real plans.
- **Possible explanations.** (1) The released checkpoint is the 500k-iteration model, while the inference script expects a 200k one. (2) The paper does not define its GED (type matching, timeouts, sample size), and the repo's `evaluate.py` depends on modules that are not in the repo. (3) The authors may have filtered out plans with missing rooms before evaluating.

### Graph2Plan: initial boxes match, refinement does not

- **Setup matches the paper.** The data split is exactly the paper's (56,511 / 12,108 / 12,110 = 70/15/15), the ground truth uses the gap-filled boxes (`gtBoxNew`) as in §6.1, and the default training config is the paper's Setting 5. Averaging per plan instead of per box gives the same numbers (0.554 / 0.570).
- **Refinement barely helps.** It improves 56.3% of boxes, but the median per-box gain is only 0.016, against +0.11 in the paper.
- **Likely causes.** Since the initial boxes match, the backbone is fine. The only released model (`Interface/model/model.pth`) is the one deployed for the interactive demo, not necessarily the paper's checkpoint, and RoIAlign changed between PyTorch 1.3 / torchvision 0.4 and current versions, which affects only the refinement branch.
- The Matlab alignment post-processing (paper: 0.75 / 0.80) was not run.

### House-GAN++: runs, but the evaluation cannot be rebuilt from the repo

- The released `pretrained.pth` loads cleanly into the generator, and inference works on the 6 bundled samples.
- `test.py` refines for 10 rounds, fixing the first k room types each round; this matches none of the paper's heur / static / dyna schedules.
- The official GED script hard-codes a different, unreleased checkpoint and reads its refinement schedule from a hyperopt result (`dict_states`) that is not released; how its FID reference images were made is not described.
- The bundled samples have 5–7 rooms. If the model was trained with the default `--target_set 8`, they are in its training set, so the demo shows that the code runs, not that the model generalizes.
- The paper's metrics need RPLAN, which requires an access request.

### MaskPLAN: ordering and the authors' own outputs match, absolute values do not

- **The paper's FID is not standard FID.** Two disjoint sets of 1,000 real plans give an FID of 5.24 with standard pytorch-fid; the paper's 1.74 and 0.14 are below this noise floor.
- **Same model and same metric give the same result.** My Our II post-processed FID (34.23) falls within the authors' archived outputs (35.42 ± 0.71 over 8 sets). Comparing my outputs directly with the authors' archive on the same 1,000 plans gives an FID of 4.55–5.71, i.e. the noise floor.
- **Raw FID is 2.7 higher than the archive** (12.16 vs. 9.51 ± 0.37). Three candidate causes, not yet separated: a 2026-09 code change in how partial inputs are sampled, a change in boundary extraction (first contour → largest contour), and TF 2.15 on CPU vs. TF 2.6 on GPU choosing different tokens at near-ties.
- **The README's "Our III" setting does not fix the room count.** It gives every room's type but no end token, so 71.8% of plans get extra rooms (7.59 vs. 6.75 on average) and only 28.2% match the room program exactly; the paper's mse_T of 0.00001 implies a fixed count. The pre-change script also crashes with `par_T=1`, so the paper's Our III cannot have come from it with these settings.
- Room-program accuracy for Our II is 35.6%. My token-level mse_T proxy (0.167) is 34× the paper's 0.00492, whose image-based computation is not released.

### Limitations of this reproduction

- Each model is evaluated on its own dataset and metric, so the rows of the results table are not comparable with each other.
- Mostly a single run with seed 0; the papers usually report mean ± std over 5 runs.
- Not done: re-running MaskPLAN with the pre-change code (~75 min) to separate the raw-FID causes; House-GAN++ metrics (needs RPLAN); Graph2Plan's Matlab post-processing. The 200k House-GAN checkpoint is not available.
- Full details and commands are in `logs/` (in Chinese).

## Status of all nine papers reviewed

| # | Paper | Official code | Status |
|---|---|---|---|
| 1 | House-GAN (ECCV 2020) | [ennauata/housegan](https://github.com/ennauata/housegan) | **Reproduced partly**: FID ✅ 11.73 vs 11.6; GED ❌ 5.8–6.6 vs 3.9 |
| 2 | House-GAN++ (CVPR 2021) | [ennauata/houseganpp](https://github.com/ennauata/houseganpp) | Inference runs on the 6 bundled samples; metrics need RPLAN |
| 3 | Aalaei et al., *Automation in Construction* 2023 | none (author's `Graph2Layout` is a stub: no model, no weights) | Not reproducible |
| 4 | MaskPLAN (CVPR 2024) | [HangZhangZ/MaskPLAN](https://github.com/HangZhangZ/MaskPLAN) | **Reproduced partly**: I > II > III ordering ✅, matches authors' own outputs ✅; absolute FID ❌; README's "Our III" setting doesn't fix room count |
| 5 | Graph2Plan (SIGGRAPH 2020) | [HanHan55/Graph2plan](https://github.com/HanHan55/Graph2plan) | **Reproduced partly**: initial box IoU ✅ 0.55 vs 0.54; refined ❌ 0.57 vs 0.66; Matlab post-processing not run |
| 6 | Wu et al., Data-driven interior plan generation (SIGGRAPH Asia 2019) | USTC drive (not GitHub) | Not started |
| 7 | HouseDiffusion (CVPR 2023) | [aminshabani/house_diffusion](https://github.com/aminshabani/house_diffusion) | Not started (needs RPLAN) |
| 8 | Tell2Design (ACL 2023) | [LengSicong/Tell2Design](https://github.com/LengSicong/Tell2Design) | Not started |
| 9 | Graph Transformer GANs / GTGAN (CVPR 2023) | none found | Not reproducible |

Third-party repos were used at these commits: housegan `1afeabd`, houseganpp `1bc6e22`, MaskPLAN `4af728a`, Graph2plan `3e53c47`.

## What's here

```
logs/      one reproduction log per paper (in Chinese): setup, every deviation, numbers, open questions
results/   metric outputs and sample-output sheets
tools/     all scripts written for this work (see below)
patches/   the only edits made to third-party code (optional pygraphviz import)
```

| Script | Purpose |
|---|---|
| `tools/gen_housegan.py` | House-GAN: generate N variations for held-out bubble diagrams; rasterize like `compute_FID.py`; save boxes |
| `tools/compat_housegan.py` | House-GAN compatibility: graph edit distance (three variants) between input and generated bubble diagrams |
| `tools/scan_pickle.py` | List the globals a pickle/`.npy` would import, before loading it |
| `tools/demo_houseganpp.py` | House-GAN++: the repo's `test.py` procedure on local paths, several variations, ground truth alongside |
| `tools/maskplan_batch_infer.py` | MaskPLAN: batched version of `Inference/MaskPLAN_Inference_iterate_cross_Deep.py` (pixel-identical outputs, checked on 4 sites × raw/post) |
| `tools/maskplan_token_mse.py` | MaskPLAN: token-level proxy for mse_T (room-programme counts) |
| `tools/fid_lists.py` | FID (pytorch-fid InceptionV3) between two image sets given id lists |
| `tools/g2p_run.py` | Graph2Plan: run the unmodified `Network/train.py` on PyTorch 2.x (shims `torch._six` for ignite 0.2.1) |
| `tools/overview_fig.py` | The overview figure above |

## Not included, and where to get it

- **Datasets and weights.** Download them from each official repo. The House-GAN data (SFU) and RPLAN may not be redistributed. MaskPLAN's checkpoint is 10.4 GB on Google Drive.
- **Third-party code.** Clone it at the commits above, then apply `patches/` where noted.

## Environment notes (RTX 5080, Windows)

- Blackwell GPUs need PyTorch ≥ 2.7 (CUDA 12.8). House-GAN, House-GAN++ and Graph2Plan run on PyTorch 2.11 with the small shims above.
- MaskPLAN's TF 2.6 / CUDA 11 stack does not support the card, and TF-DirectML was slower than CPU, so it ran on TF 2.15 CPU (Keras 2 reads the HDF5 `.keras` files). The ~1B-parameter model takes about 4 s per site in batches of 64.

## Attribution

`tools/maskplan_batch_infer.py` copies MaskPLAN's rendering and post-processing code verbatim (MIT License, Copyright (c) 2024 HangZhangZ). `tools/compat_housegan.py` copies `is_adjacent` from House-GAN (GPL-3.0, research use only). Everything else in `tools/` was written for this work. The sample sheets in `results/` show model outputs next to test-set plans from the House-GAN (LIFULL) and RPLAN data, for research use only.
