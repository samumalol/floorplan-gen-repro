# Graph2Plan 复现记录

- 论文：Hu et al., *Graph2Plan: Learning Floorplan Generation from Layout Graphs*, SIGGRAPH 2020（ACM TOG 39(4)，arXiv 2004.13204）
- 代码：<https://github.com/HanHan55/Graph2plan> @ `3e53c47`（2023-03-24），没有 license 文件（默认保留所有权利）
- 日期：2026-11-21
- 范围：用官方预训练模型跑**网络部分**的官方测试集评估。Matlab 后处理和交互界面没跑（本机没有 Matlab）

## 结论

**部分复现：初始房间框的 IoU 对上了，refinement 之后的 IoU 比论文低约 0.09；Matlab 后处理那部分没法复现。**

| 指标（测试集 12,110 个户型 / 82,269 个房间框） | 论文 | 复现 | |
|---|---|---|---|
| 初始框 IoU（B0，不做 refinement） | 0.54（§6.6，"before post-processing initially 0.54"）；Setting 3/4 是 0.54/0.56 | **0.550** | ✅ |
| refinement 后的框 IoU（B1，完整网络，Setting 5） | 0.65 / 0.66 | **0.568** | ❌ 低 0.09 |
| Matlab 对齐后处理之后的 IoU | 0.75（初始）/ 0.80（refinement） | — | 没 Matlab，没跑 |
| 栅格图像素准确率（室内 / 全图） | 论文没报 | 0.786 / 0.942 | — |

- 按户型平均也差不多：初始 0.554，refinement 0.570，所以不是平均方式造成的差别
- refinement 让 56.3% 的房间框变好了，但每个框 IoU 提升的中位数只有 0.016；论文的提升是 +0.11
- 数据划分和论文一致：train/valid/test = 56,511 / 12,108 / 12,110，正好 70/15/15；真值用的是 `gtBoxNew`（填补缝隙后的框），也和论文 §6.1 一致
- 默认训练配置就是论文的 Setting 5：`box_ref_mse`（Lreg(B1)）从第 3 个 epoch 起一直启用；`--loss_refine` 是额外加在 refinement 框上的几何损失，不在 Setting 5 里
- **可能的原因**：公开的 `Interface/model/model.pth` 是给交互界面部署用的模型，不一定是论文表格里那个 checkpoint。repo 里只有这一个模型，PostProcess 用的也是它。另外 PyTorch 1.3 → 2.11、torchvision 0.4 → 0.26 之间 RoIAlign 的实现细节可能有变化，会影响 refinement 分支，但初始框对得上，说明主干网络没受影响

## 环境

- `repro/.venv-g2p`：Python 3.10，PyTorch 2.11 + CUDA 12.8（RTX 5080），torchvision 0.26，`pytorch-ignite==0.2.1`（repo 指定的版本），tensorboardX，scipy，opencv
- **对原 repo 的改动：没有**。兼容问题都在启动脚本里处理：
  - `tools/g2p_run.py`：ignite 0.2.1 要 import `torch._six`，这个模块 PyTorch 2.0 已经删了，启动前补一个只含同名常量的 `torch._six`，然后原样执行 `train.py`
  - 命令行加 `--scheduler step`：默认的 `ReduceLROnPlateau(verbose=True)` 在新版 PyTorch 里会报错，而评估时根本用不到学习率调度器
  - `--workers 0`：Windows 上的 DataLoader 多进程
- checkpoint 用 `torch.load(weights_only=True)` 加载，109 个张量，和 `Network/model/model.py` 默认参数构建的模型严格对应，**760 万参数**

## 数据

- GitHub Release `Data.zip`（245 MB）。这次只解压了 `Network/` 下的 `.mat` 文件（`data.mat` 和 `data/data_{train,valid,test}.mat`）
- `Interface/` 下是交互界面用的 pickle 和 300 MB 的 `tf_train.npy`，这次用不到，没解压

## 没做的部分

- **Matlab 后处理**（`align_fp.m` 等 10 个文件，大约 20 KB）：用到了 `polyshape`、`digraph`、`maxk` 这些 Matlab 专有函数，GNU Octave 不支持，要跑只能整套移植成 Python（shapely + networkx）
- **交互界面**（Django）：检索部分不需要 Matlab，但生成结果之后要调 Matlab 做对齐，所以也跑不起来

## 复跑命令

```powershell
cd C:\shaoyi\repro\Graph2plan\Network
..\..\.venv-g2p\Scripts\python.exe ..\..\tools\g2p_run.py --skip_train 1 --pretrain ..\Interface\model\model.pth --workers 0 --scheduler step --suffix eval_pretrained
```

在 RTX 5080 上大约 1.5 分钟。指标写在 `Graph2plan/experiment/<日期>/DeepLayout_eval_pretrained/output/*_metrics.json`，每个户型的预测存在同目录下的 `.pkl` 里。

## 文件

- `Graph2plan/`：官方 repo（代码没改），解压进去了 `Network/data*.mat`，评估输出在 `experiment/`
- `graph2plan_data/Data.zip`：原始数据包
- `runs/g2p/sheet.png`：6 个测试户型的对照图，依次是真值框、初始框、refinement 后的框、栅格预测
