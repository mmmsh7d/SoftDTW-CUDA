# 小 γ 下的前向消融

本目录对应报告图 5、表 8 至 10 和第 8.3 节。全部实验从原始 X 和 Y 出发，输入形状为 64 × 2048 × 16。误差取种子 20261224 至 20261228 的五组相对二范数误差中位数。对每个种子都复用相同输入，逐一改变 γ。计时固定首组输入，用 CUDA Event 测量，训练和推理分别预热三轮，再打乱顺序实测九轮。

## 使用随包数据核对

在本目录运行 `python summarize.py`，只需要 Python 标准库。它检查各组样本数量和数值，按原始记录生成 summary.csv 与 diagnostic_summary.csv，并打印公式拆分对照。rel_f、rel_x 和 rel_y 是比值，乘以 100 即为报告中的百分数。表 9 直接由 crosscheck.csv 和 accuracy.csv 按方法与 γ 分组取中位数。

| 文件 | 说明 |
|---|---|
| accuracy.csv | 六种方法、五个 γ、五组输入的前向与两端梯度误差，共 150 条 |
| timings.csv | 训练与推理各九次采样，共 540 条。train=1 为训练，total_ms 包括前向、损失求和和反向 |
| diagnostics.csv | 75 条记录。C_round_once 先用 FP64 递推，再将整张 R 一次性转成 FP32，用 v5-N 的反向计算 |
| crosscheck.csv | 50 条记录。shift_only 仅改指数内的减法，restore_only 仅改 softmin 的返回公式 |
| summary.csv | 各 γ 的精度、时间、训练四分位数及显存汇总。峰值增量排除已有输入 |
| diagnostic_summary.csv | 表示精度对照的汇总。rel_x 对比独立 FP64，rel_x_to_C 对比方案 C |

## 重新运行 GPU 实验

在解压副本中运行，避免覆盖已有数据。参考环境为 Linux、RTX 3090、Python 3.12.13、PyTorch 2.10.0+cu126、CUDA Toolkit 12.6、Ninja、flash-softdtw-torch 0.1.0。环境安装方式见上级 README。选择空闲 GPU，关闭 TF32 的逻辑已包含在 cases.py。参考张量约占用 800 MiB 本地空间，由 cases.py 在 refs 目录生成。使用新的输入配置时请在新目录生成参考张量。

```bash
export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2
python build.py
python cases.py
python bench.py
python diagnose.py
python cross_build.py
python cross_test.py
python summarize.py
```

build.py 和 cross_build.py 按本目录的冻结源码生成独立 CUDA 扩展。编译时可出现未使用函数警告。bench.py 在正式测量前做长度 67 的跨块对照。ref.log、bench.log、diag.log、cross.log 和 versions.log 是本轮记录。

## 各方法的数值约定

- v5N 使用主项目的 v5-N 递推，A 在原尺度求差并保留最小前驱的原始尺度。
- B 参考 [Flash-SoftDTW 0.1.0](https://pypi.org/project/flash-softdtw-torch/0.1.0/) 的统一二进制对数尺度。Nat 为自然对数对照，将距离一次性除以 γ。反向按各自存储尺度换算差值。
- C 以 FP64 递推和保存 R，前驱差值计算后转为 FP32。距离、指数和梯度累加仍使用 FP32。reference.py 独立执行全 FP64 的距离计算、logsumexp 递推和局部 softmax 反传。
- Flash 用上述开源库及项目的 cuBLAS 距离函数。外部库用于端到端比较，公式的因果判断依据同一项目内的对照。
