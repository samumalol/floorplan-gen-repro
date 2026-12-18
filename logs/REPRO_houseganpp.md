# House-GAN++ 复现记录（进行中：缺 RPLAN 数据）

- 论文：Nauata et al., *House-GAN++: Generative Adversarial Layout Refinement Network towards Intelligent Computational Agent for Professional Architects*, CVPR 2021（arXiv 2103.02574）
- 代码：<https://github.com/ennauata/houseganpp> @ `1bc6e22`（2021-11-18）
- 日期：2026-11-20

## 当前状态

| 步骤 | 状态 |
|---|---|
| 预训练模型 | ✅ 就在 repo 里（`checkpoints/pretrained.pth`），50 个张量、635,569 个参数，和 `models.models.Generator` 严格对应 |
| 推理跑通 | ✅ 用 repo 自带的 6 个样例走了一遍 `test.py` 的流程，出图正常（`runs/hgpp_demo/sheet.png`） |
| 论文指标（FID / GED） | ⏸ **卡在数据**：需要 RPLAN 原始数据，再用 [Housegan-data-reader](https://github.com/sepidsh/Housegan-data-reader) 转成 JSON。RPLAN 要填 Google 表单申请 |

## 论文目标值（8 房间组，用 5/6/7 房间组训练）

| 方法 | FID ↓ | GED ↓ |
|---|---|---|
| House-GAN++ Ours50%-heur（Table 1 主结果） | 32.9 ± 4.9 | 3.9 ± 0.5 |
| Ours100%-heur（Table 2） | 31.2 ± 0.6 | 3.7 ± 0.1 |
| Ours-static（Table 2） | 27.3 ± 1.1 | 3.2 ± 0.1 |
| House-GAN 在 RPLAN 上（对照） | 66.4 ± 1.7 | 5.3 ± 0.0 |

论文的评估设置：从测试集随机取 1000 个气泡图，每个生成 1 个户型，重复 5 轮后报均值 ± 标准差。论文正文说，考虑到加入了门，指标定义"略有调整"，具体写在补充材料里。

## 跑通推理时发现的问题

- `test.py` 用的 refinement 方案是：先从全空的 mask 生成一次，然后跑 10 轮，每轮按房间类型编号排序，把前 k 种类型的房间固定住。这和论文里的 heur / static / dyna 方案都不完全一样
- 官方评估脚本 `scripts/evaluation_GED_v3.py` 里：
  - checkpoint 写死的是 `exp_random_types_attempt_3_A_500000_G.pth`，不是公开的 `pretrained.pth`
  - refinement 方案从 hyperopt 搜出来的 `dict_states` 里读，这个结果没有公开
  - FID 的参照图目录是 `./FID/gt_small_8/`，生成方式没写
- README 没说 `pretrained.pth` 训练时留出了哪一组。`train.py` 的默认值是 `--target_set 8`，如果按默认值训练，8 房间组就是测试集
- repo 自带的 6 个样例分别是 5/6/7 个房间，按上面的推断都在训练集里，所以 demo 出图只能说明代码能跑，**不能说明泛化能力**

## 对原 repo 的改动

`misc/utils.py` 里的 `from pygraphviz import *` 改成 try/except，和 House-GAN 那次一样。其他不动。

`tools/demo_houseganpp.py` 走的是和 `test.py` 一样的流程，另外做了几件事：
- 路径改成本机路径
- 每个气泡图出 4 个变体，旁边放真实户型对比
- 画气泡图用 networkx 的 kamada_kawai 布局，代替 graphviz
- 兼容 Pillow 10 去掉的 `ANTIALIAS`

## 拿到 RPLAN 之后的计划

1. 用 Housegan-data-reader 把 RPLAN 转成 JSON，统计 5/6/7/8 房间组的样本数，和论文（补充材料）核对
2. 在 8 房间组上：随机取 1000 个 × 5 轮
3. FID：参照图和生成图都按 `draw_masks` 的方式画（房间和门都上色）
4. GED：照 `estimate_graph` 的逻辑把门还原成连接关系，和输入图比较
5. refinement 方案跑两种：`test.py` 默认的方案，以及论文的 Ours100%-heur（每轮固定所有房间）

## 环境

和 House-GAN 共用 `repro/.venv-housegan`（PyTorch 2.11 + CUDA 12.8，RTX 5080），没有新装依赖。
