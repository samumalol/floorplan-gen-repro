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
