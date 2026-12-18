# House-GAN 复现记录

- 论文：Nauata et al., *House-GAN: Relational Generative Adversarial Networks for Graph-constrained House Layout Generation*, ECCV 2020（arXiv 2003.06988）
- 代码：<https://github.com/ennauata/housegan> @ `1afeabd`（2024-03-28）
- 日期：2026-11-20
- 范围：**用官方预训练模型做推理和评估**，没有从头训练

## 结论

| 指标（10–12 房间组，训练时留出） | 论文 Table 3 | 本次复现 | 判断 |
|---|---|---|---|
| Diversity – FID ↓ | 11.6 | **11.73** | ✅ 复现成功 |
| Compatibility – 图编辑距离 ↓ | 3.9 | **5.8 – 6.6**（随口径不同，见下） | ❌ 没复现出来 |
| Realism（用户调研） | 0.15 | – | 不可复现（人工打分） |

数据集也逐项核对过：`dataset_paper/train_data.npy` 过滤后正好是 **117,587** 个户型，五个分组的样本数（7,393 / 28,170 / 42,635 / 30,625 / 8,764）和论文 Table 1 完全一致。

## 环境

- RTX 5080（sm_120）→ 只能用 PyTorch 2.11 + CUDA 12.8。原 repo 要求的 torch 1.5 / cu101 在这张卡上跑不起来
- Python 3.11，venv：`repro/.venv-housegan`
- 依赖都装最新版，没锁 repo 里的旧版本号；`numpy<2`

## 对原 repo 的改动

只改了一处：`utils.py` 里的 `from pygraphviz import *` 改成 try/except。pygraphviz 在 Windows 上需要另装 Graphviz，而它只在训练时画图用到（`git diff` 可见）。

推理和评估都用 `repro/tools/` 下自己写的脚本，核心逻辑照抄原 repo：
- `gen_housegan.py`：数据加载、Generator、`mask_to_bb`、`bb_to_im_fid` 都直接 import 原 repo 的实现。只改了三处：路径改成参数传入；按 batch 推理（Conv-MPN 用的是全局节点索引，batch 和 batch_size=1 的结果等价）；固定随机种子（seed=0）
- `compat_housegan.py`：用数据集自己的 `is_adjacent`（0.03×256 ≈ 论文写的 "< 8 px"）把生成的框还原成气泡图，再和输入图算 GED
- `scan_pickle.py`：加载 `.npy` 之前先扫一遍 pickle 里引用的全局对象（结果只有 numpy 类型）

## 实验设置

- checkpoint：`exp_demo_D_500000.pth`，从官方 Dropbox 下载，留出 D 组（10–12 房间），训练 50 万步。key 和形状都和 `models.Generator` 一一对应，参数量 539,329
- 测试集：D 组前 5000 个气泡图（原 repo eval split 的 `[:5000]`，其中 10/11/12 房间各 1960/1799/1241 个）
- **FID**：每个气泡图出 10 个变体 → 5000 张真实图 vs 50000 张生成图，299×299，按面积从大到小填色画，存成 jpg（和 `compute_FID.py` 一样），用 `pytorch-fid` 0.3.0 计算
- **GED**：前 1000 个气泡图，每个出 1 个户型（论文写的是 X=1）。算了三种口径：
  - aligned：已知第 i 个生成房间对应输入第 i 个节点，直接数不一致的边数，这是 GED 的上界
  - GED（匹配房间类型）：networkx `graph_edit_distance`，node_match 比较房间类型
  - GED（不匹配类型）：和原 repo `evaluate.py` 的写法一致（不传 node_match）

## 结果明细

FID = **11.73**

GED（n=1000，每对最多算 15 秒）：

| | aligned | GED（匹配类型） | GED（不匹配类型，原 repo 口径） |
|---|---|---|---|
| House-GAN | 7.61 | 7.22（190 个超时） | 6.46（462 个超时 → 上界） |
| 真实户型走同一条流程 | 0.28 | 0.28 | 0.28 |
| 其中：生成时没丢房间的（449 个） | 6.00 | 5.80 | 5.30 |
| 其中：至少丢了 1 个房间的（551 个） | 8.92 | 8.37 | 7.41 |

放宽超时的检查：取前 200 个，每对最多算 60 秒，和同一批样本在 15 秒下的结果对比：

| 同样 200 个样本 | aligned | GED（匹配类型） | GED（不匹配类型） |
|---|---|---|---|
| 15 秒 | 6.98 | 6.65（27 个超时） | 5.96（81 个超时） |
| 60 秒 | 6.98 | 6.62（14 个超时） | 5.77（36 个超时） |

超时减少了一半以上，数值几乎没动（≤0.2），说明**差距不是超时造成的**。GED 收敛在 5.8–6.6 左右，还是明显高于论文的 3.9。

输入的气泡图平均有 19.4 条边。

### 诊断

- 真实户型走同一条流程，GED 只有 0.28，说明 32×32 量化和读回规则本身引入的误差很小，差距主要来自模型的输出
- 生成的房间有 **8.7%** 的 mask 全空（直接消失），**57%** 的户型至少丢了 1 个房间。真实数据的这个比例是 0%
- 房间框之间重叠的面积占户型总面积的比例：生成 37% vs 真实 20%。真实数据也有重叠，是因为 mask 的边界是闭区间（`x0:x1+1`），相邻房间会共用一格像素

## GED 对不上的可能原因

1. **checkpoint 可能不是论文里那个**：原推理脚本里写的是 `exp_with_graph_global_new_D_200000.pth`（20 万步），作者公开的是 `exp_demo_D_500000.pth`（50 万步）。FID 对得上，但 compatibility 可能不一样
2. **论文没写 GED 的具体算法**：没说要不要匹配房间类型、怎么处理超时、用了多少个样本。原 repo 的 `evaluate.py` 是更早版本的代码，依赖的 `floorplan_dataset_no_masks`、`graph`、`MyIP` 这几个模块都不在 repo 里，跑不起来
3. 房间消失会直接让 GED 变大。论文里的模型可能没这么严重，或者作者在评估前过滤掉了

## 复跑命令

```powershell
cd C:\shaoyi\repro
.venv-housegan\Scripts\python.exe tools\gen_housegan.py --data_dir data_link --ckpt housegan_data\exp_demo_D_500000.pth --target_set D --max_diagrams 5000 --n_var 10 --batch 128 --out runs\D_full
.venv-housegan\Scripts\python.exe -m pytorch_fid runs\D_full\real runs\D_full\fake --device cuda:0 --num-workers 0 --batch-size 100
.venv-housegan\Scripts\python.exe tools\compat_housegan.py --samples runs\D_full\samples.npz --n 1000 --timeout 15 --workers 28
```

用时（RTX 5080 / 32 线程）：生成约 10 分钟（主要花在存 55k 张 jpg），FID 约 3 分钟，GED（n=1000）约 8 分钟。

## 文件

- `housegan/`：官方 repo（只改了 `utils.py`）
- `housegan_data/`：官方 Dropbox 包（600 MB；**数据只能用于非商业研究**，代码是 GPL-3.0 且同样限研究用途）
- `data_link/train_data.npy`：`dataset_paper/train_data.npy` 的副本（原 repo 要求文件名必须是这个）
- `runs/D_full/`：生成结果、`samples.npz`、`sheet.png`（出图对比）
- `tools/`：上面提到的几个脚本
