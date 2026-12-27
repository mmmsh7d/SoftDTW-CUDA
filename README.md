# SoftDTW-CUDA

用 PyTorch 和 CUDA 实现可微分的时间序列对齐。项目比较了五种 GPU 实现，重点研究分块、算子融合和浮点舍入对长序列训练的影响。仓库包含源码、RTX 3090 实测数据和离线核验脚本。

[CUDA 内核](csrc/soft_dtw_kernels.cu) · [PyTorch 接口](soft_dtw.py) · [完整复现说明](REPRODUCE.md) · [反向消融](ablation_norm/) · [前向消融](ablation_gamma/)

## 快速核对实验数据

在项目根目录运行以下命令。核对已有数据只需要 Python 标准库，无需显卡。汇总脚本会根据原始记录重新生成 CSV。

```bash
git clone https://github.com/mmmsh7d/SoftDTW-CUDA.git
cd SoftDTW-CUDA
python verify.py
python benchmarks/summarize_v5_a.py
python ablation_norm/summarize.py
cd ablation_gamma
python summarize.py
cd ..
```

## 默认算子 v5-A 在 RTX 3090 上的复测

`SoftDTWLoss()` 默认使用 **v5-A**。它保留 v5-N 的归一化反向传播，只改前向 softmin。令 m 为三个前驱的最小代价，先用原始代价求差，再计算 `m - γ log Σ exp((m - aᵢ) / γ)`。当平滑修正量趋近于零时，直接保留 m，避免先除以 γ 再乘回造成的舍入误差。

以独立 FP64 递推为参照。前三个百分数列是 X 梯度相对 L2 误差，耗时是从 X、Y 到两端梯度的毫秒数。Flash 指 Flash-SoftDTW 0.1.0，计时包含构造距离矩阵。

| γ | v5-N 误差 | v5-A 误差 | Flash 误差 | v5-N (ms) | v5-A (ms) | Flash (ms) | A 相对 N 配对耗时 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.1106% | **0.1106%** | 0.1167% | 83.82 | 85.00 | 132.91 | +1.41% |
| 1 | 0.1392% | **0.1392%** | 0.1608% | 83.71 | 84.81 | 132.96 | +1.38% |
| 0.1 | 0.3134% | **0.2342%** | 0.3168% | 82.89 | 84.09 | 132.86 | +1.42% |
| 0.01 | 0.4017% | **0.1983%** | 0.2424% | 82.87 | 84.10 | 132.90 | +1.42% |
| 0.001 | 1.4132% | **0.2215%** | 0.5455% | 82.90 | 84.13 | 132.87 | +1.44% |

- **精度**  γ = 0.01、0.001 时，v5-A 相对 v5-N 的 X 梯度误差中位数分别下降 50.6% 和 84.3%，分别有 3/5 和 4/5 组低于 Flash。γ = 1 和 2 时，v5-A 与 v5-N 的误差相同。
- **推理与显存**  γ = 0.01 时，v5-N、v5-A、Flash 推理分别用时 17.06、17.23、20.96 ms，训练峰值增量分别为 1040、1040、3328 MiB。v5-A 仍只保存一张完整的累计代价表。
- **分类训练**  [仿真心电](results/ecg_v5_a.csv)使用 L = 512、γ = 0.5，训练 12 轮。v5-N 与 v5-A 三组验证准确率逐组一致，均为 99.33%、99.67%、99.00%。总训练时间中位数分别为 4.11 和 4.14 秒，峰值均为 181.6 MiB。该实验没有显示分类准确率提升。

PyTorch 2.10.0、CUDA 12.6、FP32，关闭 TF32。每组 64 对序列，长度 2048，通道数 16。每个 γ 使用相同的 5 组输入，每组预热 3 次、随机交错测量 9 次。时间先取组内中位数，再取组间中位数。末列先按组计算耗时变化率，再取中位数。75 条记录的前向和两端梯度相对误差均与合并前的独立实验一致。

[正确性测试](results/v5_a/correctness.log) · [误差明细](results/v5_a/accuracy.csv) · [1350 条计时记录](results/v5_a/timings.csv) · [含推理与显存的汇总](results/v5_a/summary.csv) · [复测命令](REPRODUCE.md)

## 五版 CUDA 实现与开源对照（原始实验）

测试使用单张 RTX 3090，FP32，B = 64，序列长度 2048，通道数 16，γ = 1。推理从原始序列算到损失，训练再对两端输入求梯度。每个方法预热 5 次后随机交错测量 10 次，表中为中位数。显存是相对已有输入的 PyTorch 峰值分配增量。

| 实现 | 关键方法 | 前向与反向 (ms) | 推理 (ms) | 训练显存 (MiB) |
|---|---|---:|---:|---:|
| v1 | 反对角线波前 | 556.55 | 138.28 | 5120 |
| v2 | 共享内存滚动复用 | 242.94 | 44.39 | 4096 |
| v3 | 融合距离计算，仅推理 | — | 68.87 | — |
| v4 | 32 × 32 分块与 Warp Shuffle | **64.71** | 26.75 | 4096 |
| v5 原版 | 块内计算距离和输入梯度 | 80.84 | **17.12** | **1040** |
| Flash-SoftDTW 0.1.0 | 外部基线 | 132.30 | 21.02 | 3328 |
| torchdtw 0.5.1 | 外部基线 | 316.15 | 39.40 | 4096 |

[逐轮计时](results/dec24/runs.csv) · [不同长度与输入接口的汇总](results/dec24/medians.csv) · [通道数和缓存消融](results/ablation/)

## 梯度精度

- **反向传播**。参考 [Flash-SoftDTW](https://pypi.org/project/flash-softdtw-torch/0.1.0/) 的局部归一化，v5-N 直接在线程束内传递加权梯度。γ = 1 时，五组输入相对于独立 FP64 递推的 X 梯度误差中位数从 4.147% 降至 0.139%。[反向消融数据](ablation_norm/results/summary.csv)
- **前向递推**。小 γ 下，方案 A（现为 v5-A） 在原始尺度保留最小前驱代价。γ = 0.01 时，X 梯度误差中位数从 0.402% 降至 0.198%，训练峰值增量仍为 1040 MiB。该消融仅对首组输入计时，合并后的五组复测见上文。[γ 扫描](ablation_gamma/summary.csv) · [公式拆分对照](ablation_gamma/crosscheck.csv)

## 在 GPU 上使用

需要可用的 CUDA GPU、匹配的 PyTorch 和 CUDA Toolkit、C++ 编译器和 Ninja。首次调用会编译扩展。完整环境、外部依赖及重测命令见 [REPRODUCE.md](REPRODUCE.md)。

```python
import torch
from soft_dtw import SoftDTWLoss

x = torch.randn(8, 128, 16, device="cuda", requires_grad=True)
y = torch.randn(8, 128, 16, device="cuda", requires_grad=True)
loss = SoftDTWLoss(gamma=0.01)(x, y)  # 默认 v5_a，按批次取均值
loss.backward()
```

复现旧默认 v5-N 请指定 `backend="v5_norm"`，原版 v5 使用 `backend="v5_base"`。函数接口为 `soft_dtw_v5_a` 和 `soft_dtw_v5_norm`。合并前的 A、B、C 在独立实验目录中保留。分类实验见 [仿真心电](experiments/compare_v5_ecg.py) 和 [UCR ECG200](experiments/ecg200.py)，公开数据集按需下载。

## 参考资料

- [Cuturi & Blondel, Soft-DTW, ICML 2017](https://proceedings.mlr.press/v70/cuturi17a.html)
- [Schmidt & Hundt, cuDTW++](https://github.com/asbschmidt/cuDTW)
- [Dao et al., FlashAttention, NeurIPS 2022](https://arxiv.org/abs/2205.14135)
- [BGU SoftDTW-CUDA-Torch](https://github.com/BGU-CS-VIL/sdtw-cuda-torch) · [torchdtw](https://pypi.org/project/torchdtw/0.5.1/) · [Flash-SoftDTW](https://pypi.org/project/flash-softdtw-torch/0.1.0/)
