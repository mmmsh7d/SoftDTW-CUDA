# 环境与复现说明

## v5-A 主算子复测

默认 `SoftDTWLoss()` 采用 `backend="v5_a"`。函数接口是 `soft_dtw_v5_a(x, y, gamma)`。v5-A 在原代价尺度取三个前驱的最小值 m，直接计算 `m - gamma * log(sum(exp((m - a_i) / gamma)))`，反向复用 v5-N 的归一化与加权梯度传递。训练和无梯度推理都使用同一套前向公式。复现此前默认行为请显式指定 `backend="v5_norm"`。保留的 `v5_base` 不做局部权重归一化。

使用下文 PyTorch 2.10.0、CUDA 12.6 的环境。外部对照依赖 flash-softdtw-torch 0.1.0，调用本项目主算子本身无需该库。在根目录执行下列命令，重测请使用独立副本，避免覆盖归档记录。

```bash
python tests/test_correctness.py
python benchmarks/bench_v5_a.py
python benchmarks/summarize_v5_a.py
python experiments/compare_v5_ecg.py --centered
```

- `results/v5_a/accuracy.csv` 记录 5 个种子、5 个 γ 和 3 种方法的前向与两端梯度误差。采用 64 对长度 2048、通道 16 的 FP32 输入，关闭 TF32，参考为独立 FP64 递推。脚本默认重新计算参考值。本轮复用相同种子与 γ 的缓存，复现时可在 ablation_gamma 中运行 `python cases.py`，随后在项目根目录为基准命令添加 `--ref-dir ablation_gamma/refs`。
- `timings.csv` 从 X、Y 开始计时，训练包含损失求和及两端输入梯度，推理关闭梯度记录。每个种子与 γ 的每种方法在两种模式各预热 3 次，交错测量 9 次，共 1350 条记录。训练和推理分别先取种子内中位数，再取 5 个种子的中位数。配对耗时变化先计算同种子下相对于 v5-N 的变化率，再取中位数。显存为已分配输入之外的峰值增量，取全部实测轮次最大值。
- `results/v5_a/summary.csv` 可用 `python benchmarks/summarize_v5_a.py` 离线生成。误差列为比值，paired_train_delta_pct_vs_norm 为百分数。表 10 为合并前的独立实验，使用第一组输入计时，不能和本轮复测的绝对耗时混用。
- `results/ecg_v5_a.csv` 为三组配对初始化的仿真心电实验。每次训练 12 轮，长度 512，批量 32，γ = 0.5，初始化种子为 0、1、2。旧的 v5 与 v5-N 复测仍使用不带 `--centered` 的命令，写入 ecg_v5.csv。


## 展示后的新增实验（报告第 7、8 节）

[前向精度消融](ablation_gamma/README.md) 包含 γ 扫描、公式拆分和累计代价表舍入实验。图 5 和表 8 至 10 对应同一轮测量。进入 ablation_gamma 目录，运行 `python summarize.py` 即可用随包 CSV 复核统计，无需 GPU。该目录冻结了合并前的实验实现，主算子已采用方案 A。

## v5-N 与原版 v5 的反向消融

`backend="v5_norm"` 对应合并 A 之前的 v5-N。用 `backend="v5_base"` 复现原版。显式 `flash`、`tiled_fused` 和旧函数 `soft_dtw_flash(x, y)` 均保留原行为。函数式优化接口为 `soft_dtw_v5_norm(x, y)`。参数 `normalize=True` 计算 Soft-DTW divergence，与反向局部归一化独立。

参考 [Feiteng Li 的 Flash-SoftDTW 0.1.0](https://pypi.org/project/flash-softdtw-torch/0.1.0/) 的反向局部归一化思路，v5-N 在原 32×32 分块内核上，使用三个前驱的最小代价作为指数基准，归一化后直接向前驱传递加权梯度。两条路径通过编译期模板共享同一前向与梯度写回逻辑。使用本项目后端无需安装第三方 Flash-SoftDTW。

```python
from soft_dtw import SoftDTWLoss
# x 和 y 为带梯度的 CUDA 张量，形状分别为 [B, M, C] 与 [B, N, C]。
loss = SoftDTWLoss(gamma=1.0, backend="v5_norm")(x, y)
loss.backward()
baseline = SoftDTWLoss(backend="v5_base")
```

从项目根目录运行以下命令。首次调用会编译 CUDA 扩展。请在副本中复测，避免覆盖原始 CSV。

```bash
python tests/test_correctness.py
python benchmarks/bench_v5_norm.py
python experiments/compare_v5_ecg.py
```

- `results/v5_integrated.csv` 为合并后的双版本核验。RTX 3090，PyTorch 2.10.0+cu126，B=64、L=2048、C=16、γ=1，五个种子。独立 FP64 参考按 8 对分批计算，FP32 计时仍用 64 对。两版 X 梯度相对误差中位数分别为 4.147% 和 0.139%。前反向耗时中位数为 79.15 和 81.92 ms，配对增加 3.50%，显存峰值增量均为 1040 MiB。
- 汇报第 5、6 页的梯度误差均取报告表 7 中五个种子的中位数，保留两位小数。首批结果在 results/dec24/fp64.csv。汇报第 6 页与报告表 7 采用完整消融轮次，原版、仅归一化和直接传递三者的配对额外开销分别为 0%、25.75% 和 2.50%。各轮参与的方法和 GPU 负载不同，不能将两轮绝对耗时混用。该实验的冻结源码、逐次记录及复现说明位于 [ablation_norm](ablation_norm/README.md)，该子目录独立运行。进入该目录后用 `python summarize.py` 离线核对。
- `results/ecg_v5.csv` 为五类仿真心电的独立复测，L=512、B=32、γ=0.5、12 轮。两版验证准确率在三个初始化种子上逐组相同。旧实验、原版标签及图表均保持原口径。

## 汇报第 5 页的性能数据及报告表 2、3

本次基准使用 RTX 3090、Linux、Python 3.12.13、PyTorch 2.10.0+cu126、CUDA Toolkit 12.6，sm_86。先安装匹配的 PyTorch、开发工具和编译器，再从项目根目录运行。torchdtw 和 flash-softdtw-torch 均使用 PyPI 源码构建。服务器使用隔离的本地依赖目录，下面给出在新虚拟环境中的等价安装命令。

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126
export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2
python -m pip install ninja wheel setuptools 'setuptools-scm>=9.2.2' numpy numba==0.61.2
python -m pip install --no-build-isolation --no-binary=torchdtw,flash-softdtw-torch torchdtw==0.5.1 flash-softdtw-torch==0.1.0
python -m pip install git+https://github.com/BGU-CS-VIL/sdtw-cuda-torch.git@f752273f07da14848a69bff132c57ab8e26c40fb
# 原机使用 CUDA 11.8 的 NVVM 编译 Numba。驱动支持系统 NVVM 时可跳过下一行。
export NUMBA_TOOLKIT=/usr/local/cuda-11.8
python compare_dtw.py --bgu
python ref64.py --bgu
python summarize.py
```

不安装 BGU 时去掉两处 --bgu，可单独测两个新库与本项目实现。verify.py 需要完整的原始数据。CUDA_HOME 应指向实际的 12.6 工具包。若使用多卡服务器，先通过 CUDA_VISIBLE_DEVICES 指定空闲卡。原始验证记录用两张同型号 GPU 分别做性能和双精度复核，所有性能计时均在同一张卡上完成。

- results/dec24/runs.csv 记录 1250 条 CUDA Event 耗时及 PyTorch 分配峰值增量。五档长度各自连续生成一批序列，种子 20261224，顺序 2048、512、1024、256、128。每个方法先预热 5 次，再交错计时 10 轮。各列分别取中位数生成 medians.csv。训练不包含优化器和模型更新。
- XY 从原始序列开始，训练包括两端输入梯度。D 从预计算距离表开始，训练只返回距离梯度。v3、v5 没有独立 D 接口，v3 没有反向。两种模式不可混排。Flash 指 Feiteng Li 的开源库，v5 是本项目独立实现。
- checks.csv 记录相对 FP32 v4 的输出与输入梯度差异，包含一个矩形小样本和五档长度。fp64.csv 为 2048 的独立双精度复核。rel 是整个张量差值的二范数除以参考二范数，max 是最大绝对差。v3 只记录前向。ref64.py 先消耗与基准相同的小样本随机数，再生成首批长序列。v4 在这个长度上做 FP64 反向需要 117760 字节共享内存，超过该卡 100352 字节上限，改用 FP64 v1 交叉检查。FP32 性能测量包括 v4。
- 安装包 SHA-256 校验值为 torchdtw 0.5.1 的 038666c5931a0afed78f2f7e54d117e6725769533cc4afc5f83e3189cc87732c 和 flash-softdtw-torch 0.1.0 的 1379dfb1d7295aa3264221ab12f083c1237c078a1cb6b46f75fe4642a3fc16ec。日志保留测量输出及 Numba 的低并行度提示，已省略主机路径、设备标识。

## 新增实验

实测为 Linux x86_64、RTX 3090、驱动 535.183.01、Python 3.12.13、PyTorch 2.10.0+cu126、CUDA Toolkit 12.6.85。需要 g++、nvcc、Ninja 及可用的 CUDA 设备。CUDA_HOME 指向当前机器实际安装的匹配工具包。以下以 RTX 3090 为例。

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install ninja numpy matplotlib
export TORCH_CUDA_ARCH_LIST=8.6
export MAX_JOBS=2
python benchmarks/ablation.py
python benchmarks/paired.py
python benchmarks/stability.py
python experiments/ecg200.py
```

- ablation.py 从 csrc/soft_dtw_kernels.cu 生成 build_cache_control/control.cu。缓存对照把 R 的存储扩为两层，在第二层写入 D，反向直接读取。同一程序内分别加载两套扩展。仓库包含本轮生成的对照源码，原版 CUDA 源码不受影响。编译耗时不计入结果。
- 随机种子 20261219。timings.csv 每种组合 3 轮，每轮 2 次预热和 7 次记录，单位 ms。各段中位数独立计算。v5 的距离、DP 和梯度计算融合，缺失的子阶段留空，不能当 0。timings.csv 显存列受分段持有中间张量影响，不能与单次 backward 混用。equivalence.csv 是每种形状的输出及两端梯度最大绝对差，另三组双精度检查见 timing.log。
- paired.csv 记录种子 301 至 305，按种子先取 9 次中位数，再统计种子间中位数与范围。缓存净收益用各个种子两种方案的中位数之差，再取中位数。单次完整反传的峰值增量以 MiB 计。
- stability.csv 固定 8 对输入，种子 20261219。CPU 诊断同时改变局部权重与累加方法，未安装到原 CUDA 算子。v4 的距离梯度和 v5 的输入梯度使用各自的 FP64 自动求导参考。表 6 给出每组 8 对序列的最大相对误差。
- ecg200.csv 每个后端训练五次。experiments/train_timeseries.py 在随附副本中给 train_and_eval 增加可选 seed 参数，原默认值仍为 0。ECG200 保持官方划分、长度 96，批量 20。脚本按需从 https://www.timeseriesclassification.com/aeon-toolkit/ECG200.zip 下载。若网络受限，可将该包中的 ECG200_TRAIN.txt、ECG200_TEST.txt 分别以 ECG200_TRAIN.tsv、ECG200_TEST.tsv 文件名放入 data/。原始 ZIP 的 SHA-256 为 755937ea37849346ea20033666b19d17345bb039971e8fa33458b16b62c09380。
- 运行 python verify.py 可用 Python 标准库快速检查随附记录，无需 GPU。verify.py 针对本轮数据，若在其他机器重跑，不保证性能排序相同。

## 历史对照与仿真训练

原始正确性、批量扩展和仿真心电使用 Python 3.10.12、PyTorch 2.7.1+cu118、CUDA 11.8。需使用相应 PyTorch 与 CUDA 环境。合成数据由程序生成。历史日志节选在 baseline.log。Roofline 若由基准程序生成，仅作模型估算。

```bash
python tests/test_correctness.py
python benchmarks/bench_kernels.py
python experiments/train_timeseries.py --dataset ecg_clinical --seq-len 512 --batch-size 32 --epochs 12
```

以下命令只用于复核旧版 CSV，不用于新版表 2、3。旧版测试应使用独立环境，避免替换上文已安装的新库。另需 torchdtw 0.5.0（本次从 PyPI 源码编译）、Numba 0.61.2、pysdtw 0.0.5 及 BGU 官方实现。先安装与编译环境匹配的依赖，再运行以下命令。首次编译 torchdtw 需要本机 CUDA 开发环境，预编译包是否可用取决于平台。

```bash
python -m pip install numba==0.61.2 pysdtw==0.0.5 torchdtw==0.5.0
python -m pip install git+https://github.com/BGU-CS-VIL/sdtw-cuda-torch.git@f752273f07da14848a69bff132c57ab8e26c40fb
python benchmarks/bench_sota_2026.py
```

本次 535 驱动下，Numba 先用 CUDA 11.8 初始化 NVVM 路径，再恢复 CUDA 12.6 环境供 PyTorch 编译扩展。必要时将下列代码在同一进程运行，替代最后一条命令。无此需求时直接运行正常脚本。缺少外部库时相应方法会跳过，检查控制台发现的方法和结果 CSV。pysdtw 两个最长点报错 701，保留为 NaN。原开源库运行记录节选见 comparison.log。

```python
import os, runpy
home = os.environ["CUDA_HOME"]
os.environ["CUDA_HOME"] = "/usr/local/cuda-11.8"
from numba.cuda.cuda_paths import get_cuda_paths
get_cuda_paths()
os.environ["CUDA_HOME"] = home
runpy.run_path("benchmarks/bench_sota_2026.py", run_name="__main__")
```
