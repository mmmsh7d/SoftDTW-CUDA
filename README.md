# SoftDTW-CUDA

用 PyTorch 和 CUDA 实现可微分的时间序列对齐。项目比较了五种 GPU 实现，重点研究分块、算子融合和浮点舍入对长序列训练的影响。仓库包含源码、RTX 3090 实测数据和离线核验脚本。

[CUDA 内核](csrc/soft_dtw_kernels.cu) · [PyTorch 接口](soft_dtw.py) · [完整复现说明](REPRODUCE.md) · [反向消融](ablation_norm/) · [前向消融](ablation_gamma/)

## 快速核对实验数据

在项目根目录运行以下命令。核对已有数据只需要 Python 标准库，无需显卡。两个消融脚本会根据原始记录重新生成汇总 CSV。

```bash
git clone https://github.com/mmmsh7d/SoftDTW-CUDA.git
cd SoftDTW-CUDA
python verify.py
python ablation_norm/summarize.py
cd ablation_gamma
python summarize.py
cd ..
```

## 五版 CUDA 实现与开源对照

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
- **前向递推**。小 γ 下，实验方案 A 在原始尺度保留最小前驱代价。γ = 0.01 时，X 梯度误差中位数从 0.402% 降至 0.198%，训练峰值增量仍为 1040 MiB。此轮与上表独立计时。[γ 扫描](ablation_gamma/summary.csv) · [公式拆分对照](ablation_gamma/crosscheck.csv)

## 在 GPU 上使用

需要可用的 CUDA GPU、匹配的 PyTorch 和 CUDA Toolkit、C++ 编译器和 Ninja。首次调用会编译扩展。完整环境、外部依赖及重测命令见 [REPRODUCE.md](REPRODUCE.md)。

```python
import torch
from soft_dtw import SoftDTWLoss

x = torch.randn(8, 128, 16, device="cuda", requires_grad=True)
y = torch.randn(8, 128, 16, device="cuda", requires_grad=True)
loss = SoftDTWLoss(gamma=1.0, backend="v5_norm")(x, y).mean()
loss.backward()
```

默认后端为 `v5_norm`。复现上表原版 v5 请用 `v5_base`。小 γ 的前向方案 A、B、C 位于独立实验目录。分类实验见 [仿真心电](experiments/compare_v5_ecg.py) 和 [UCR ECG200](experiments/ecg200.py)，公开数据集按需下载。

## 参考资料

- [Cuturi & Blondel, Soft-DTW, ICML 2017](https://proceedings.mlr.press/v70/cuturi17a.html)
- [Schmidt & Hundt, cuDTW++](https://github.com/asbschmidt/cuDTW)
- [Dao et al., FlashAttention, NeurIPS 2022](https://arxiv.org/abs/2205.14135)
- [BGU SoftDTW-CUDA-Torch](https://github.com/BGU-CS-VIL/sdtw-cuda-torch) · [torchdtw](https://pypi.org/project/torchdtw/0.5.1/) · [Flash-SoftDTW](https://pypi.org/project/flash-softdtw-torch/0.1.0/)
