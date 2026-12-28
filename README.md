# SoftDTW-CUDA

基于 PyTorch 和 CUDA 实现 Soft-DTW。为什么融合距离计算后推理加快，训练却变慢了？反向权重已经归一化，为什么小 γ 下长序列梯度仍然失准？本项目通过配对实验定位原因，并将验证后的改动合并到默认算子 v5-A。

[CUDA 内核](csrc/soft_dtw_kernels.cu) · [PyTorch 接口](soft_dtw.py) · [完整复现说明](REPRODUCE.md) · [反向消融](ablation_norm/) · [前向消融](ablation_gamma/)

## 本项目的实现与发现

分块波前与融合距离已有 [SoftDTW-CUDA-Torch](https://arxiv.org/abs/2602.17206) 等工作，反向局部归一化参考 [Flash-SoftDTW](https://github.com/lifeiteng/Flash-SoftDTW)。本项目把三项设计分别放回同一套 CUDA 实现中检验。以下结果来自 RTX 3090，FP32，B = 64、L = 2048、C = 16，各项只在同轮实验内比较。

1. **在相同梯度归约下测量距离重算的净开销。** 在 v5 中保持分块调度和无原子归约不变，只切换距离缓存。缓存多占 1024 MiB，逐组配对后训练时间节省量的中位数为 7.88 ms，缓存版的训练时间中位数仍比 v4 长 8.21 ms。重算只能解释部分差距。[缓存对照](results/ablation/paired.csv)
2. **在同一个反向内核里完成权重分配和输入梯度写回。** v5-N 在每个格点算出三份加权梯度，沿分块边界传递，在块内直接归约到 X 和 Y。γ = 1 时，仅归一化已将 X 梯度相对误差从 4.147% 降至 0.139%。进一步省去距离重算并直接传递加权梯度后，误差中位数保持 0.139%，相对原版的训练耗时增幅从 25.75% 收窄到 2.50%。[逐步反向消融](ablation_norm/results/summary.csv)
3. **定位小 γ 下仍然失准的运算。** 固定反向代码，把前向改动拆成“先求差再缩放”和“直接从原尺度最小代价中减去修正量”。γ = 0.001 时，前者单独使用的 X 梯度误差与 v5-N 逐组相同，后者单独使用与完整 v5-A 逐组相同。五组中位数从 1.4132% 降至 0.2215%。在额外对照里，即使只将 FP64 累计表一次性转回 FP32，误差仍有 0.1900%。[拆分实验](ablation_gamma/crosscheck.csv) · [原版与完整方案](ablation_gamma/accuracy.csv) · [一次舍入对照](ablation_gamma/diagnostic_summary.csv)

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
