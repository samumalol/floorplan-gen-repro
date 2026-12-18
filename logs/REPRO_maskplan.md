# MaskPLAN 复现记录

- 论文：Zhang, Savov, Dillenburger, *MaskPLAN: Masked Generative Layout Planning from Partial Input*, CVPR 2024
- 代码：<https://github.com/HangZhangZ/MaskPLAN> @ `4af728a`（2026-09-03），MIT 协议
- 日期：2026-11-20
- 范围：用官方 checkpoint `All_Base_Deep_cross`（README 主推的推理配置）做推理和评估，没有训练

## 结论

**部分复现：模型能跑，三种设置的排序和论文一致，和作者自己的存档在同一口径下基本吻合；但论文的绝对数值没法对上，Our III 的参数设置也有问题。**

| 设置 | 论文 fid_img | 我的 FID raw / post（标准 FID，n=1000） | 论文 mse_T | 我的 mse_T 近似值 |
|---|---|---|---|---|
| Our I | 4.182 | 25.9 / 38.8 | 0.289 | 0.369 |
| Our II | 1.741 | 12.2 / 34.2 | 0.00492 | 0.167 |
| Our III | 0.139 | 7.7 / 32.0 | 0.00001 | 0.131 |
| （真值互比的噪声下限） | — | 5.24 | — | — |

1. ✅ **排序一致**：raw 和 post 两种口径下都是 FID I > II > III，mse_T 也是 I > II > III
2. ✅ **和作者存档一致**：Our II 的 post FID 34.2，落在作者存档 35.4 ± 0.7 的范围内；我的结果和存档直接互比，FID 是 4.5–5.7，基本就是噪声下限
3. ❌ **绝对值对不上**：论文的 fid_img（1.741、0.139）比标准 FID 的噪声下限还低，算法没公开。mse_T 也一样，论文的 Our II 值比我算的低了 34 倍
4. ⚠️ **README 的 Our III 参数和论文不符**：`--par_T 1 --par_L 1 --par_A 1` 只给了每个房间的类型，没给结束 token，房间数量没固定。结果是给定的房间类型 100% 原样保留，但 71.8% 的户型模型又多加了房间（生成/真值平均房间数 7.59/6.75），只有 28.2% 的房间构成完全一致。论文 Our III 的 mse_T = 0.00001，说明论文里房间数是给定的。另外，旧版脚本在 `par_T=1` 时会因为 `choice(valid-1, valid)` 不放回采样直接报错，所以论文的 Our III 也不可能是用旧脚本加这组参数跑出来的
5. ⚠️ Our II 的 raw FID 比作者存档高 2.7 个点（post 对上了），可能的原因见下面"我跑的结果"一节

## 第 3 篇（Aalaei 2023）为什么跳过

一作 GitHub 上的 `Graph2Layout` 只有前后处理代码。`Layout_generator.py` 调用的 `gen` 从来没定义过，模型结构、权重、输入 CSV 都没有，没法复现。

## 环境

- 原环境：TF 2.6 GPU + CUDA 11.3 + cuDNN 8.2（conda）。RTX 5080 是 Blackwell（sm_120），CUDA 11 的库不支持；Windows 原生 TF 在 2.10 之后也不能用 GPU
- 试过 TF 2.10 + DirectML 插件（经 DX12 用 GPU）：每次前向 1331 ms，比 CPU 还慢，放弃
- **最终用的环境**：TF 2.15.1 **CPU 版**，Python 3.11，`repro/.venv-maskplan`。还是 Keras 2，能直接读作者那些 HDF5 格式的 `.keras` 文件
- 模型 `Base`：embed 800，latent 3072，16 头，编码器 4 层、解码器 6 层，共 **987.8M 参数**。checkpoint 解压后 11.85 GB。CPU 上每次前向约 200 ms

## 数据和权重

- 预处理好的 RPLAN 数据就在 repo 的 `Processed_data/` 里，不需要再申请 RPLAN
- 边界图：解压 `parsed_img/img_room_sqe/0.7z`，一共 80,788 张
- checkpoint：从 Google Drive 下载 `All_Base_Deep_cross.7z`（10.4 GB）。同一个文件夹里还有 `All_Base_Deep_vec`、`All_Large_Single_cross`、`All_Large_Single_vec`，这次没用
- 测试集：`Test_set.npy`，一共 8079 个 id（数据集的 10%）。脚本默认只跑前 1000 个
- 作者自己的推理存档（`Inference/samples_25_PartialInput/all_variants.7z`）：Base_Deep_cross 一共 8078 张，就是 Our II 设置（随机 25% 部分输入），当时没记随机种子

## 做了什么

1. **原脚本跑通**：`Inference/MaskPLAN_Inference_iterate_cross_Deep.py --test_cases 4 --seed 0`，代码一行没改
2. **批量版**（`tools/maskplan_batch_infer.py`）：原脚本每个 token、每个户型都单独调一次模型（batch=1），1000 个户型在 CPU 上要好几个小时。批量版把同一套自回归循环放到 64 个户型上一起跑，每一行的输入、跳过条件、下标计算都照抄原脚本；部分输入的随机采样也按原顺序逐个户型进行；出图和后处理代码是原样复制的
3. **等价性验证**：同样 seed=0、同样 4 个户型，批量版和原脚本的 raw/post 共 **8 张图逐像素完全一致**
4. **真值图**：用作者的 `Inference/Generate_GroundTruth.py --format cross` 生成全部 8078 张
5. **FID**：`tools/fid_lists.py`，用的是 pytorch-fid 的 InceptionV3（2048 维）和 Frechet 距离公式，按 id 列表取图

## 论文目标值（Table 1）

| 设置 | 输入 | fid_img | mse_T | mse_A | mse_S |
|---|---|---|---|---|---|
| Our I | 只给边界 B | 4.182 | 0.28941 | 10.638 | 8.662 |
| Our II | B + 随机 25% 的 T/C/A/S/R | 1.741 | 0.00492 | 7.405 | 2.764 |
| Our III | B + 完整的 T/C/A | 0.139 | 0.00001 | 1.947 | 0.442 |

论文和补充材料都**没写 FID 的具体算法**：用多少张图、比 raw 还是 post、用哪个 FID 实现，都没交代。repo 里也没有算 FID/MSE 的代码。

## FID 的量纲问题

| 对比（标准 pytorch-fid，图片 128→299） | n | FID |
|---|---|---|
| 真值（前 1000）vs 真值（第 1000–2000）：**噪声下限** | 1000 | **5.24** |
| 作者存档 raw vs 真值 | 1000 | 8.95 |
| 作者存档 raw vs 真值 | 8078 | 5.71 |
| 作者存档 post vs 真值 | 1000 | 34.87 |
| 作者存档 post vs 真值 | 8078 | 31.81 |

论文报的 Our II = 1.741、Our III = 0.139，**比标准 FID 在 n=1000 下两组真值互比的噪声下限（5.24）还低**。所以论文的 fid_img 不是标准 Inception FID 在这个样本量上的结果，绝对值没法直接对。另外，post（后处理后规整成矩形的图）和真值的渲染风格不一样，FID 会被明显拉高；raw 和真值走的是同一套 VQ 解码渲染，所以更接近。

能验证的是：
- (a) 我跑的结果和作者存档在**同一口径**下 FID 一致
- (b) Our I > Our II > Our III 的排序和论文一致

## 我跑的结果

### Our II（默认设置：B + 随机 25% 部分输入），测试集前 1000 个，seed=0

| 对比（标准 FID，n=1000） | 我跑的 | 作者存档（8 组 × 1000 张） |
|---|---|---|
| post vs 真值 | **34.23** | 35.42 ± 0.71（34.22 – 36.23） ✅ 在范围内 |
| raw vs 真值 | **12.16** | 9.51 ± 0.37（8.95 – 10.09） ⚠️ 偏高 |
| 我的 vs 作者存档（同一批 1000 个户型） | raw 5.71 / post 4.55 | ≈ 真值互比的噪声下限 5.24 |

- token 层面：房间构成（各类型房间数量）完全猜对的比例是 35.6%，生成/真值平均房间数 6.63/6.75。mse_T 的近似值是 0.167，论文报的是 0.00492，差了 34 倍。论文是从渲染图反推数量向量，可能还做了归一化，这部分代码没公开，所以没法直接比
- **raw 偏高的可能原因**（post 对上了，说明生成内容的分布没问题）：
  1. 作者存档是 2024 年用旧代码生成的，2026-09 的修改改了部分输入的采样方式：旧的 `choice(valid-1)+1` 永远不会把最后一个房间作为已知输入，新的 `choice(valid)+1` 会
  2. 同一次修改把边界提取从"第一条轮廓"改成了"最大的那条轮廓"
  3. 运行平台不同：TF 2.15 CPU 对比 TF 2.6 GPU，概率差不多的 token 在 argmax 时可能选得不一样
  - raw 的画法新旧版本是等价的：`draw_approx_hull_polygon` 一开头就把画布清零了
  - 要分开这几个因素，得用旧版代码（`4af728a^`）再跑 1000 个户型，大约 75 分钟，这次没做

### Our I / Our III

| | raw FID | post FID | mse_T 近似值 | 房间构成完全一致 | 平均房间数（生成/真值） |
|---|---|---|---|---|---|
| Our I（只给 B） | 25.92 | 38.78 | 0.369 | 7.5% | 5.35 / 6.75 |
| Our II | 12.16 | 34.23 | 0.167 | 35.6% | 6.63 / 6.75 |
| Our III（README 参数） | 7.71 | 32.05 | 0.131 | 28.2% | 7.59 / 6.75 |

Our III 的房间构成比 Our II 还差，原因见"结论"第 4 条：没给结束 token，房间数没固定。

用时（i9-14900KF，CPU，batch 64）：Our II 4.3 s/户型，Our III 3.2 s/户型，Our I 4.5 s/户型，每组 1000 个户型约 55–75 分钟。

## 复跑命令

```powershell
cd C:\shaoyi\repro
# 真值图（在 repo 根目录运行，需要 PYTHONPATH=.）
cd MaskPLAN; $env:PYTHONPATH='.'; ..\.venv-maskplan\Scripts\python.exe Inference\Generate_GroundTruth.py --format cross --test_cases 8078; cd ..
# Our II / III / I
.venv-maskplan\Scripts\python.exe tools\maskplan_batch_infer.py --ckpt maskplan_ckpt\All_Base_Deep_cross\All --test_cases 1000 --seed 0 --batch 64 --out runs\maskplan_ourII
.venv-maskplan\Scripts\python.exe tools\maskplan_batch_infer.py --ckpt maskplan_ckpt\All_Base_Deep_cross\All --test_cases 1000 --seed 0 --batch 64 --out runs\maskplan_ourIII --par_T 1 --par_L 1 --par_A 1 --par_S 0 --par_R 0
.venv-maskplan\Scripts\python.exe tools\maskplan_batch_infer.py --ckpt maskplan_ckpt\All_Base_Deep_cross\All --test_cases 1000 --seed 0 --batch 64 --out runs\maskplan_ourI --par_T 0 --par_L 0 --par_A 0 --par_S 0 --par_R 0
# FID
.venv-housegan\Scripts\python.exe tools\fid_lists.py --ids runs\maskplan_eval\test_first1000.txt --a MaskPLAN\Inference\GroundTruth_cross\raw --b runs\maskplan_ourII\raw
```

## 文件

- `MaskPLAN/`：官方 repo（**代码没改**），另外解压了 `parsed_img/img_room_sqe/0/`，链接了 `MaskPLAN_Trained/All_Base_Deep_cross` → `maskplan_ckpt/`，生成了 `Inference/GroundTruth_cross/` 和 `Inference/Base_Deep_cross/`（原脚本的 4 个户型）
- `maskplan_ckpt/`：checkpoint（.7z 10.4 GB + 解压后 11.9 GB）
- `maskplan_author_samples/`：作者的推理存档
- `runs/maskplan_*`：我跑的结果（raw/post 图 + `tokens.npz`），`runs/maskplan_equiv/compare.png` 是对照图
