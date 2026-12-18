# Floor plan generation

We reviewed nine studies on residential floor plan generation and ran four released models. House-GAN came close to its published image score, but the generated layouts required more edits to recover the requested room connections. Graph2Plan reproduced the initial box accuracy more closely than the refinement gain. MaskPLAN preserved the ordering of its input settings. House-GAN++ ran on six examples.

[Read the four-page report](report/floorplan_generation.pdf) · [Download the nine BibTeX entries](report/floorplans.bib) · [Inspect all 1,000 GED scores](checks/ged.csv)

![Four rows of outputs from House-GAN, House-GAN++, MaskPLAN and Graph2Plan](report/figs/fig1_repro.png)

*Figure 1. The first two rows pair an input graph and reference plan with three generated layouts. The MaskPLAN row shows partial input, reference, raw prediction, post-processed prediction and the authors’ archived output. The Graph2Plan row shows reference, initial and refined boxes followed by the raster prediction. Each row uses a different example.*

## Results

Compare the published and local values **within each row**. The models use different datasets and protocols. A lower Fréchet Inception Distance (FID) means the two image feature distributions are closer. A lower graph edit distance (GED) means fewer edits are needed to match the room graphs. Higher intersection over union (IoU) means greater overlap with reference boxes.

| Model | Evaluation | Published | Local run | Sample |
|---|---|---:|---:|---|
| House-GAN | FID, 10-12 rooms | 11.6 | **11.730** | 5,000 reference plans and 50,000 predictions |
| House-GAN | GED, 10-12 rooms | 3.9 | **6.071** | 1,000 graph pairs, room types ignored locally |
| House-GAN++ | FID / GED, 8 rooms | 32.9 / 3.9 | Inference only | 6 example graphs and 24 outputs |
| Graph2Plan | Box IoU, initial / refined | 0.54 / 0.66 | **0.550 / 0.568** | 82,269 boxes in 12,110 plans |
| MaskPLAN I | FID, outline only | 4.182 | **25.915** | 1,000 sites |
| MaskPLAN II | FID, 25% of attributes | 1.741 | **12.155** | Same sites |
| MaskPLAN III | FID, types, locations and adjacency | 0.139 | **7.709** | Same sites |

All MaskPLAN settings include the boundary. The table uses raw images for local FID and excludes MATLAB alignment for Graph2Plan. Most local scores come from one run. Local FID uses `pytorch-fid` with 2,048-dimensional Inception features.

## Reproduction analysis

### House-GAN

The filtered dataset contained 117,587 plans before the room-count split. The five groups contained 7,393, 28,170, 42,635, 30,625 and 8,764 plans. We used the 10-12-room group and generated ten variations for each of 5,000 inputs.

- **Graph matching.** We used the first variation for the first 1,000 inputs. We kept one node per requested room, including rooms with empty masks. We connected two boxes if their separation on each axis was below 0.03 in normalized coordinates. Each edge insertion or deletion cost one, and room types were ignored.
- **Exact search.** The 15-second search timed out on 462 pairs and gave a mean upper bound of 6.463. Branch and bound improved 148 scores and established an exact mean of **6.071** under the local definition. Reversing the graphs and renumbering the nodes reproduced all 1,000 scores. Applying the same extraction to reference plans yielded 0.284.
- **Empty masks.** Of 542,810 masks, 47,238 (8.7%) were empty. At least one mask was empty in 28,444 of 50,000 layouts (56.9%). Multiple boxes covered 37.0% of the total area covered by generated boxes, compared with 19.7% for reference plans.

| Requested rooms | All masks nonempty, n | Mean GED | At least one empty mask, n | Mean GED |
|---|---:|---:|---:|---:|
| 10 | 211 | 4.20 | 199 | 6.09 |
| 11 | 162 | 5.80 | 191 | 6.59 |
| 12 | 76 | 6.30 | 161 | 8.06 |
| **All** | **449** | **5.131** | **551** | **6.837** |

The association holds within each room count. Its cause remains uncertain. The local checkpoint was saved at 500,000 iterations, while the upstream FID script defaults to 200,000. The effect of that difference was not tested.

### House-GAN++

The released `pretrained.pth` generated four layouts for each of six bundled graphs with five to seven rooms. The demo fixes a growing set of room types over ten rounds. The [GED evaluation script](https://github.com/ennauata/houseganpp/blob/1bc6e22f7987067e49388af7f38aac21f65b6614/scripts/evaluation_GED_v3.py#L498-L512) defines its own `dict_states` thresholds. We lacked the checkpoint specified there and the held-out RPLAN split. The demo therefore provides no estimate of eight-room test performance.

### Graph2Plan

The train, validation and test splits contained 56,511, 12,108 and 12,110 plans. We compared the predictions to the gap-filled reference boxes (`gtBoxNew`). Refinement improved 46,293 of 82,269 boxes (56.3%). The mean gain was **0.0173** and the median was 0.0158. The published increase before alignment was 0.12 (Section 6.6). Giving each plan equal weight yielded 0.554 and 0.570. We used `Interface/model/model.pth` and did not run MATLAB alignment.

### MaskPLAN

All three input settings preserved the published ordering of FID. The absolute scores differed. For setting II, we scored both sets of outputs against the same 1,000 raw reference plans.

| Setting II | Authors’ archived outputs | Our outputs |
|---|---:|---:|
| Raw FID | 8.954 | 12.155 |
| Post-processed FID | 34.866 | 34.225 |

Two disjoint sets of 1,000 real plans gave an FID of 5.235. That value depends on the sample. It cannot identify how the paper computed FID. The same site IDs also do not guarantee identical sampled partial inputs.

Setting III supplied room types without fixing the end of the sequence. The model added rooms in 718 of 1,000 cases. Counts matched every reference room type in **28.2%** of cases, compared with **35.6%** in setting II. The local count check uses tokens and differs from the paper’s image-based error.

## Nine papers reviewed

The numbering follows the PDF. Papers 1-6 cover room placement and graph-based generation. Papers 7-9 cover vector geometry and partial design inputs. “Review only” means we did not run the model. A dash means no code link is listed here.

| # | Paper | Venue | Code | Local evaluation |
|---:|---|---|---|---|
| 1 | [Data-driven interior plan generation for residential buildings](https://wutomwu.github.io/publications/2019-DeepLayout/paper.pdf) | ACM TOG 2019 | — | Review only |
| 2 | [House-GAN: Relational Generative Adversarial Networks for Graph-constrained House Layout Generation](https://arxiv.org/abs/2003.06988) | ECCV 2020 | [housegan](https://github.com/ennauata/housegan) | FID and exact unlabeled GED |
| 3 | [Graph Transformer GANs for Graph-Constrained House Generation](https://arxiv.org/abs/2303.08225) | CVPR 2023 | — | Review only |
| 4 | [House-GAN++: Generative Adversarial Layout Refinement Network towards Intelligent Computational Agent for Professional Architects](https://arxiv.org/abs/2103.02574) | CVPR 2021 | [houseganpp](https://github.com/ennauata/houseganpp) | Inference on six example graphs |
| 5 | [Graph2Plan: Learning Floorplan Generation from Layout Graphs](https://arxiv.org/abs/2004.13204) | ACM TOG 2020 | [Graph2plan](https://github.com/HanHan55/Graph2plan) | Box IoU before alignment |
| 6 | [Architectural layout generation using a graph-constrained conditional Generative Adversarial Network (GAN)](https://doi.org/10.1016/j.autcon.2023.105053) | Automation in Construction 2023 | — | Review only |
| 7 | [HouseDiffusion: Vector Floorplan Generation via a Diffusion Model with Discrete and Continuous Denoising](https://openaccess.thecvf.com/content/CVPR2023/papers/Shabani_HouseDiffusion_Vector_Floorplan_Generation_via_a_Diffusion_Model_With_Discrete_CVPR_2023_paper.pdf) | CVPR 2023 | [house_diffusion](https://github.com/aminshabani/house_diffusion) | Review only |
| 8 | [Tell2Design: A Dataset for Language-Guided Floor Plan Generation](https://aclanthology.org/2023.acl-long.820/) | ACL 2023 | [Tell2Design](https://github.com/LengSicong/Tell2Design) | Review only |
| 9 | [MaskPLAN: Masked Generative Layout Planning from Partial Input](https://openaccess.thecvf.com/content/CVPR2024/papers/Zhang_MaskPLAN_Masked_Generative_Layout_Planning_from_Partial_Input_CVPR_2024_paper.pdf) | CVPR 2024 | [MaskPLAN](https://github.com/HangZhangZ/MaskPLAN) | FID and exact room counts by type |

## Reproduce the checks

### Verify the reported GED without datasets or weights

From the repository root, run the following with Python 3.10 or later. The script reads the included [per-pair results](checks/ged.csv) using the Python standard library. It checks the counts, means and bounds used in Figure 2.

```sh
python checks/summary.py
```

### Recompute GED from a saved House-GAN run

Use Python with NumPy and Node.js. The example assumes that `runs/D_full/` contains `samples.npz` and `samples_compat_house-gan.npy` from the [House-GAN run log](logs/REPRO_housegan.md). Substitute your run directory if it lives elsewhere. The commands regenerate `checks/graphs.json` and replace `checks/ged.csv`. Keep a copy of the original CSV if you use different predictions.

```sh
python checks/prepare.py runs/D_full
node checks/exact.cjs
python checks/summary.py
```

The [algorithm notes](checks/README.txt) explain the search bounds and the node permutations stored in the CSV. The reported 6.071 applies to this sample and this unlabeled graph construction. The checks do not rerun neural inference.

### Run the models

The original experiments used Windows and an RTX 5080. House-GAN, House-GAN++ and Graph2Plan ran on PyTorch 2.11. MaskPLAN ran on TensorFlow 2.15 on CPU with a batch size of 64. The Chinese logs preserve the original commands, environment changes and intermediate results. Use the table above for the final scores. In particular, the earlier timeout estimates in the logs predate the exact GED calculation.

| Model | Upstream revision | Setup and commands | Saved example |
|---|---|---|---|
| House-GAN | [`1afeabd`](https://github.com/ennauata/housegan/tree/1afeabd) | [Run log](logs/REPRO_housegan.md) | [Sample sheet](results/housegan_sheet.png) |
| House-GAN++ | [`1bc6e22`](https://github.com/ennauata/houseganpp/tree/1bc6e22) | [Run log](logs/REPRO_houseganpp.md) | [Sample sheet](results/houseganpp_sheet.png) |
| Graph2Plan | [`3e53c47`](https://github.com/HanHan55/Graph2plan/tree/3e53c47) | [Run log](logs/REPRO_graph2plan.md) | [Sample sheet](results/graph2plan_sheet.png) |
| MaskPLAN | [`4af728a`](https://github.com/HangZhangZ/MaskPLAN/tree/4af728a) | [Run log](logs/REPRO_maskplan.md) | [Comparison](results/maskplan_compare.png) |

Obtain third-party repositories, datasets and weights separately from the authors. Follow the directory layouts in the run logs and apply the optional PyGraphviz patches where indicated. RPLAN requires an access request. The report and sample sheets include selected examples for research use.

## Repository contents

| Directory | Contents |
|---|---|
| [report/](report/) | Four-page PDF, original comparison figure and nine BibTeX entries |
| [checks/](checks/) | Exact GED solver, input preparation, summary script and 1,000 per-pair scores |
| [logs/](logs/) | Four original run logs in Chinese |
| [results/](results/) | Sample sheets, Graph2Plan metrics, FID comparisons and MaskPLAN token statistics |
| [tools/](tools/) | Original generation and evaluation scripts, including the historical figure script |
| [patches/](patches/) | Optional PyGraphviz import patches for House-GAN and House-GAN++ |

## Attribution

`tools/maskplan_batch_infer.py` includes rendering and post-processing code from MaskPLAN (MIT License, Copyright © 2024 HangZhangZ). `tools/compat_housegan.py` uses the House-GAN adjacency rule from `is_adjacent`. Consult the upstream projects for their respective code, weight and dataset terms. The examples include plans derived from LIFULL and RPLAN.
