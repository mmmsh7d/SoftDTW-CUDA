"""
Comprehensive RTX 3090 benchmark & Roofline analysis for CUDA Soft-DTW:
  - v0: PyTorch Naive loop
  - oss: Mainstream open-source Numba-CUDA (`pysdtw` / Maghoumi `pytorch-softdtw-cuda`)
  - v1: CUDA Global Memory Wavefront (+ cuBLAS bmm)
  - v2: CUDA Shared Memory 3-Diag E+Q Rolling (+ cuBLAS bmm)
  - v3: IO-Aware Fused Forward (thread-level rolling SMEM)
  - v4: 32x32 Warp-Tiled Coalesced + Warp-Shuffle (+ cuBLAS bmm)
  - v5: Flash-SoftDTW (32x32 Warp-Tiled IO-Aware Fused Forward & Direct grad_X/grad_Y Backward)

Outputs:
  - results/bench_length_scaling.csv   : Pure DP, End-to-End Training (X,Y->gX,gY), Inference & Memory
  - results/bench_batch_scaling.csv    : SM saturation & coalescing vs batch size B
  - results/fig1_latency_speedup.png   : End-to-End Training & Inference latency (including OSS & v5 Flash)
  - results/fig2_memory_scaling.png    : Training & Inference Peak GPU Memory comparison
  - results/fig3_roofline_batch.png    : Batch scaling (v2 vs v4 vs v5) + RTX 3090 Roofline plot
"""

from __future__ import annotations

import csv
import math
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.open_source_baseline import (
    get_open_source_backend_name,
    run_open_source_softdtw,
)
from soft_dtw import (
    SoftDTWLoss,
    pairwise_sq_euclidean,
    soft_dtw_flash,
    soft_dtw_from_dist,
    soft_dtw_fused_forward,
)

# RTX 3090 (Ampere GA102) theoretical hardware specs
RTX3090_PEAK_TFLOPS_FP32 = 35.58  # TFLOPS
RTX3090_PEAK_BW_GBS = 936.2       # GB/s


def cuda_time_ms(fn, warmup: int = 5, iters: int = 20) -> tuple[float, float]:
    """Return (median_ms, delta_peak_mem_mb) using CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()

    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))

    peak_mem = torch.cuda.max_memory_allocated()
    delta_mb = max(0.0, (peak_mem - base_mem) / (1024.0 * 1024.0))
    return statistics.median(times), delta_mb


def run_length_scaling(results_dir: Path):
    device = torch.device("cuda")
    B = 64
    C = 16
    gamma = 1.0
    lengths = [64, 128, 256, 512, 1024, 2048]
    oss_name = get_open_source_backend_name()
    if oss_name:
        print(f"Detected open-source GPU baseline: {oss_name}")
    else:
        print("NOTE: Optional `pysdtw`/`numba` not installed; skipping OSS column (`pip install pysdtw numba`).")

    rows = []
    print(f"\n=== End-to-End Training (X,Y -> Loss -> grad_X,grad_Y) & Inference (B={B}, C={C}, FP32) ===")
    header = (
        f"{'L':>5} | {'OSS(tr)':>9} {'v1(tr)':>8} {'v4(tr)':>8} {'v5Flash':>8} {'v5/v1':>6} | "
        f"{'v4(inf)':>8} {'v5(inf)':>8} | "
        f"{'TrMem v1/v4/v5 (MB)':>22} | {'InfMem v4/v5':>13}"
    )
    print(header)
    print("-" * len(header))

    for L in lengths:
        x = torch.randn(B, L, C, device=device, dtype=torch.float32)
        y = torch.randn(B, L, C, device=device, dtype=torch.float32)
        D_base = pairwise_sq_euclidean(x, y).detach()

        # --- v0 PyTorch (timed up to L=128) ---
        if L <= 128:
            def run_v0_e2e():
                xg, yg = x.detach().requires_grad_(True), y.detach().requires_grad_(True)
                SoftDTWLoss(gamma=gamma, backend="pytorch", reduction="sum")(xg, yg).backward()
            t_v0_e2e, _ = cuda_time_ms(run_v0_e2e, warmup=1, iters=3)
        else:
            t_v0_e2e = float("nan")

        # --- Mainstream Open-Source CUDA Baseline (pysdtw / Maghoumi Numba-CUDA) ---
        t_oss_e2e, mem_oss_e2e = float("nan"), float("nan")
        if oss_name is not None:
            try:
                def run_oss_e2e():
                    xg, yg = x.detach().requires_grad_(True), y.detach().requires_grad_(True)
                    run_open_source_softdtw(xg, yg, gamma=gamma).sum().backward()
                t_oss_e2e, mem_oss_e2e = cuda_time_ms(run_oss_e2e, warmup=2, iters=8)
            except Exception as exc:
                # Maghoumi / pysdtw Numba-CUDA fails at L >= 1024 (CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES [701]
                # or block-size > 1024 hardware limit)
                print(f"OSS failed at L={L}: {exc}")
                t_oss_e2e, mem_oss_e2e = float("nan"), float("nan")

        # --- Pure DP kernel Fwd+Bwd on precomputed D (for Roofline continuity) ---
        def run_v1_dp():
            D = D_base.detach().requires_grad_(True)
            soft_dtw_from_dist(D, gamma=gamma, backend="global").sum().backward()
        t_v1_dp, _ = cuda_time_ms(run_v1_dp)

        def run_v2_dp():
            D = D_base.detach().requires_grad_(True)
            soft_dtw_from_dist(D, gamma=gamma, backend="shared").sum().backward()
        t_v2_dp, _ = cuda_time_ms(run_v2_dp)

        def run_v4_dp():
            D = D_base.detach().requires_grad_(True)
            soft_dtw_from_dist(D, gamma=gamma, backend="tiled").sum().backward()
        t_v4_dp, _ = cuda_time_ms(run_v4_dp)

        # --- End-to-End Training: (X, Y) -> SoftDTW -> (grad_X, grad_Y) ---
        def run_v1_e2e():
            xg, yg = x.detach().requires_grad_(True), y.detach().requires_grad_(True)
            SoftDTWLoss(gamma=gamma, backend="global", reduction="sum")(xg, yg).backward()
        t_v1_e2e, mem_v1_tr = cuda_time_ms(run_v1_e2e)

        def run_v2_e2e():
            xg, yg = x.detach().requires_grad_(True), y.detach().requires_grad_(True)
            SoftDTWLoss(gamma=gamma, backend="shared", reduction="sum")(xg, yg).backward()
        t_v2_e2e, mem_v2_tr = cuda_time_ms(run_v2_e2e)

        def run_v4_e2e():
            xg, yg = x.detach().requires_grad_(True), y.detach().requires_grad_(True)
            SoftDTWLoss(gamma=gamma, backend="tiled", reduction="sum")(xg, yg).backward()
        t_v4_e2e, mem_v4_tr = cuda_time_ms(run_v4_e2e)

        def run_v5_e2e():
            xg, yg = x.detach().requires_grad_(True), y.detach().requires_grad_(True)
            SoftDTWLoss(gamma=gamma, backend="flash", reduction="sum")(xg, yg).backward()
        t_v5_e2e, mem_v5_tr = cuda_time_ms(run_v5_e2e)

        # --- End-to-End Inference: (X, Y) -> distance (no_grad) ---
        def run_v1_inf():
            with torch.no_grad():
                D = pairwise_sq_euclidean(x, y)
                _ = soft_dtw_from_dist(D, gamma=gamma, backend="global")
        t_v1_inf, mem_v1_inf = cuda_time_ms(run_v1_inf)

        def run_v4_inf():
            with torch.no_grad():
                D = pairwise_sq_euclidean(x, y)
                _ = soft_dtw_from_dist(D, gamma=gamma, backend="tiled")
        t_v4_inf, mem_v4_inf = cuda_time_ms(run_v4_inf)

        def run_v3_inf():
            with torch.no_grad():
                _ = soft_dtw_fused_forward(x, y, gamma=gamma)
        t_v3_inf, mem_v3_inf = cuda_time_ms(run_v3_inf)

        def run_v5_inf():
            with torch.no_grad():
                _ = soft_dtw_flash(x, y, gamma=gamma)
        t_v5_inf, mem_v5_inf = cuda_time_ms(run_v5_inf)

        # Roofline GFLOP/s calculations
        cells = B * L * L
        gflops_v1_dp = (cells * 45.0) / (t_v1_dp * 1e-3) / 1e9
        gflops_v2_dp = (cells * 45.0) / (t_v2_dp * 1e-3) / 1e9
        gflops_v4_dp = (cells * 45.0) / (t_v4_dp * 1e-3) / 1e9
        # v5 Flash Training total FLOPs: Fwd (3C + 20) + Bwd (3C recompute + 25 DP + 6C gradXY) = (12C + 45) FLOPs/cell
        gflops_v5_tr = (cells * (12.0 * C + 45.0)) / (t_v5_e2e * 1e-3) / 1e9
        gflops_v5_inf = (cells * (3.0 * C + 20.0)) / (t_v5_inf * 1e-3) / 1e9

        oss_str = f"{t_oss_e2e:7.2f}ms" if not math.isnan(t_oss_e2e) else ("  >1024X" if oss_name and L > 1024 else "     N/A")
        tr_mem_str = f"{mem_v1_tr:5.0f}/{mem_v4_tr:5.0f}/{mem_v5_tr:5.0f}"
        inf_mem_str = f"{mem_v4_inf:5.0f}/{mem_v5_inf:4.1f}M"
        print(
            f"{L:5d} | {oss_str:>9} {t_v1_e2e:6.2f}ms {t_v4_e2e:6.2f}ms {t_v5_e2e:6.2f}ms {t_v1_e2e/t_v5_e2e:5.2f}x | "
            f"{t_v4_inf:6.2f}ms {t_v5_inf:6.2f}ms | "
            f"{tr_mem_str:>22} | {inf_mem_str:>13}"
        )

        rows.append({
            "B": B, "L": L, "C": C,
            "t_v0_e2e_ms": t_v0_e2e,
            "t_oss_e2e_ms": t_oss_e2e,
            "t_v1_dp_ms": t_v1_dp,
            "t_v2_dp_ms": t_v2_dp,
            "t_v4_dp_ms": t_v4_dp,
            "t_v1_e2e_ms": t_v1_e2e,
            "t_v2_e2e_ms": t_v2_e2e,
            "t_v4_e2e_ms": t_v4_e2e,
            "t_v5_e2e_ms": t_v5_e2e,
            "speedup_v5_over_v1_e2e": t_v1_e2e / t_v5_e2e,
            "speedup_v5_over_oss_e2e": (t_oss_e2e / t_v5_e2e) if not math.isnan(t_oss_e2e) else float("nan"),
            "t_v1_inf_ms": t_v1_inf,
            "t_v3_inf_ms": t_v3_inf,
            "t_v4_inf_ms": t_v4_inf,
            "t_v5_inf_ms": t_v5_inf,
            "mem_oss_train_mb": mem_oss_e2e,
            "mem_v1_train_mb": mem_v1_tr,
            "mem_v2_train_mb": mem_v2_tr,
            "mem_v4_train_mb": mem_v4_tr,
            "mem_v5_train_mb": mem_v5_tr,
            "mem_v1_inf_mb": mem_v1_inf,
            "mem_v4_inf_mb": mem_v4_inf,
            "mem_v3_inf_mb": mem_v3_inf,
            "mem_v5_inf_mb": mem_v5_inf,
            "gflops_v1_dp": gflops_v1_dp,
            "gflops_v2_dp": gflops_v2_dp,
            "gflops_v4_dp": gflops_v4_dp,
            "gflops_v5_tr": gflops_v5_tr,
            "gflops_v5_inf": gflops_v5_inf,
        })

    csv_path = results_dir / "bench_length_scaling.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {csv_path}")
    return rows, oss_name


def run_batch_scaling(results_dir: Path):
    """Demonstrate SM occupancy saturation & coalescing impact vs Batch Size B (RTX 3090: 82 SMs)."""
    device = torch.device("cuda")
    L = 512
    C = 16
    gamma = 1.0
    batches = [1, 4, 16, 32, 64, 82, 128, 164, 256]

    rows = []
    print(f"\n=== Batch Scaling (End-to-End Training & Flash Inference, L={L}, C={C}) ===")
    print(
        f"{'B':>5} | {'v2(tr)':>8} {'v4(tr)':>8} {'v5Flash(tr)':>11} {'v5Flash(inf)':>12} | "
        f"{'v2 pairs/s':>11} {'v4 pairs/s':>11} {'v5(tr) p/s':>11} {'v5(inf) p/s':>11}"
    )
    print("-" * 102)

    for B in batches:
        x = torch.randn(B, L, C, device=device, dtype=torch.float32)
        y = torch.randn(B, L, C, device=device, dtype=torch.float32)

        def run_v2_tr():
            xg, yg = x.detach().requires_grad_(True), y.detach().requires_grad_(True)
            SoftDTWLoss(gamma=gamma, backend="shared", reduction="sum")(xg, yg).backward()

        def run_v4_tr():
            xg, yg = x.detach().requires_grad_(True), y.detach().requires_grad_(True)
            SoftDTWLoss(gamma=gamma, backend="tiled", reduction="sum")(xg, yg).backward()

        def run_v5_tr():
            xg, yg = x.detach().requires_grad_(True), y.detach().requires_grad_(True)
            SoftDTWLoss(gamma=gamma, backend="flash", reduction="sum")(xg, yg).backward()

        def run_v5_inf():
            with torch.no_grad():
                soft_dtw_flash(x, y, gamma=gamma)

        t_v2, _ = cuda_time_ms(run_v2_tr)
        t_v4, _ = cuda_time_ms(run_v4_tr)
        t_v5_tr, _ = cuda_time_ms(run_v5_tr)
        t_v5_inf, _ = cuda_time_ms(run_v5_inf)

        tp_v2 = B / (t_v2 * 1e-3)
        tp_v4 = B / (t_v4 * 1e-3)
        tp_v5_tr = B / (t_v5_tr * 1e-3)
        tp_v5_inf = B / (t_v5_inf * 1e-3)
        print(
            f"{B:5d} | {t_v2:7.2f}m {t_v4:7.2f}m {t_v5_tr:10.2f}m {t_v5_inf:11.2f}m | "
            f"{tp_v2:11.1f} {tp_v4:11.1f} {tp_v5_tr:11.1f} {tp_v5_inf:11.1f}"
        )
        rows.append({
            "B": B, "L": L,
            "t_v2_e2e_ms": t_v2,
            "t_v4_e2e_ms": t_v4,
            "t_v5_e2e_ms": t_v5_tr,
            "t_v5_inf_ms": t_v5_inf,
            "throughput_v2_pairs_per_s": tp_v2,
            "throughput_v4_pairs_per_s": tp_v4,
            "throughput_v5_tr_pairs_per_s": tp_v5_tr,
            "throughput_v5_inf_pairs_per_s": tp_v5_inf,
        })

    csv_path = results_dir / "bench_batch_scaling.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {csv_path}")
    return rows


def generate_plots(len_rows: list[dict], batch_rows: list[dict], oss_name: str | None, results_dir: Path):
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib/numpy not installed; skipping plot generation (CSVs are saved).")
        return

    plt.rcParams.update({
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 160,
    })

    Ls = [r["L"] for r in len_rows]

    # --- Fig 1: End-to-End Training & Inference Latency ---
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6))
    ax = axes[0]
    if oss_name:
        oss_pts = [(r["L"], r["t_oss_e2e_ms"]) for r in len_rows if not math.isnan(r["t_oss_e2e_ms"])]
        if oss_pts:
            ax.plot([p[0] for p in oss_pts], [p[1] for p in oss_pts], "x--", lw=2, label=f"Open-Source ({oss_name})")
    ax.plot(Ls, [r["t_v1_e2e_ms"] for r in len_rows], "o-", lw=2, label="v1 Global + cuBLAS")
    ax.plot(Ls, [r["t_v2_e2e_ms"] for r in len_rows], "s-", lw=2, label="v2 Shared E+Q + cuBLAS")
    ax.plot(Ls, [r["t_v4_e2e_ms"] for r in len_rows], "D-", lw=2, label="v4 32x32 Warp-Tiled + cuBLAS")
    ax.plot(Ls, [r["t_v5_e2e_ms"] for r in len_rows], "*-", lw=2.5, markersize=9, label="v5 Flash-SoftDTW (Fused Fwd+Bwd)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(Ls)
    ax.set_xticklabels([str(x) for x in Ls])
    ax.set_xlabel("Sequence Length L (B=64, C=16)")
    ax.set_ylabel("Latency (ms, log scale)")
    ax.set_title("End-to-End Training Latency (X,Y -> grad_X,grad_Y)")
    ax.legend(fontsize=8.5)

    ax = axes[1]
    ax.plot(Ls, [r["t_v1_inf_ms"] for r in len_rows], "o-", lw=2, label="v1 Global + cuBLAS")
    ax.plot(Ls, [r["t_v3_inf_ms"] for r in len_rows], "^--", lw=1.8, label="v3 Thread-Fused (0 MB)")
    ax.plot(Ls, [r["t_v4_inf_ms"] for r in len_rows], "D-", lw=2, label="v4 Warp-Tiled + cuBLAS (O(L^2) mem)")
    ax.plot(Ls, [r["t_v5_inf_ms"] for r in len_rows], "*-", lw=2.5, markersize=9, label="v5 Flash-SoftDTW (Fast + 0 MB!)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(Ls)
    ax.set_xticklabels([str(x) for x in Ls])
    ax.set_xlabel("Sequence Length L (B=64, C=16)")
    ax.set_ylabel("Latency (ms, log scale)")
    ax.set_title("End-to-End Inference Latency")
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(results_dir / "fig1_latency_speedup.png")
    plt.close(fig)

    # --- Fig 2: Peak Memory Comparison (Training & Inference) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    x_pos = np.arange(len(Ls))
    w = 0.25

    ax = axes[0]
    ax.bar(x_pos - w, [r["mem_v1_train_mb"] for r in len_rows], width=w, label="v1 Global (D + R + E + bmm)")
    ax.bar(x_pos,     [r["mem_v4_train_mb"] for r in len_rows], width=w, label="v4 Warp-Tiled (D + R + bmm)")
    ax.bar(x_pos + w, [r["mem_v5_train_mb"] for r in len_rows], width=w, label="v5 Flash-SoftDTW (Only R!)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(x) for x in Ls])
    ax.set_xlabel("Sequence Length L (B=64, C=16)")
    ax.set_ylabel("Peak Training Memory (MB, log)")
    ax.set_title("End-to-End Training Peak GPU Memory")
    ax.set_yscale("log")
    ax.legend(fontsize=8.5)

    ax = axes[1]
    ax.bar(x_pos - w, [r["mem_v1_inf_mb"] for r in len_rows], width=w, label="v1 Global (D + R)")
    ax.bar(x_pos,     [r["mem_v4_inf_mb"] for r in len_rows], width=w, label="v4 Warp-Tiled (D)")
    ax.bar(x_pos + w, [max(0.05, r["mem_v5_inf_mb"]) for r in len_rows], width=w, label="v5 Flash-SoftDTW (<0.1 MB)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(x) for x in Ls])
    ax.set_xlabel("Sequence Length L (B=64, C=16)")
    ax.set_ylabel("Peak Inference Memory (MB, log)")
    ax.set_title("End-to-End Inference Peak GPU Memory")
    ax.set_yscale("log")
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(results_dir / "fig2_memory_scaling.png")
    plt.close(fig)

    # --- Fig 3: Batch Scaling & RTX 3090 Roofline ---
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.5))

    ax = axes[0]
    Bs = [r["B"] for r in batch_rows]
    ax.plot(Bs, [r["throughput_v2_pairs_per_s"] for r in batch_rows], "s-", lw=2, label="v2 Shared Uncoalesced (Train)")
    ax.plot(Bs, [r["throughput_v4_pairs_per_s"] for r in batch_rows], "D-", lw=2, label="v4 Warp-Tiled + cuBLAS (Train)")
    ax.plot(Bs, [r["throughput_v5_tr_pairs_per_s"] for r in batch_rows], "*-", lw=2.5, markersize=9, label="v5 Flash-SoftDTW (Train)")
    ax.plot(Bs, [r["throughput_v5_inf_pairs_per_s"] for r in batch_rows], "^--", lw=2, label="v5 Flash-SoftDTW (Inference)")
    ax.axvline(82, color="gray", linestyle="--", alpha=0.7, label="RTX 3090 SMs (82)")
    ax.set_xlabel("Batch Size B (L=512, C=16)")
    ax.set_ylabel("Throughput (sequence pairs / sec)")
    ax.set_title("Batch Parallelism: Coalescing & SM Saturation")
    ax.legend(fontsize=8)

    ax = axes[1]
    ai_grid = np.logspace(-1, 3.0, 220)
    roof_gflops = np.minimum(RTX3090_PEAK_TFLOPS_FP32 * 1e3, ai_grid * RTX3090_PEAK_BW_GBS)
    ax.loglog(ai_grid, roof_gflops, "k-", lw=2, label="RTX 3090 FP32 Roofline")

    r1024 = next((r for r in len_rows if r["L"] == 1024), len_rows[-1])
    L_ref, C_ref = r1024["L"], r1024["C"]
    ai_v1 = 45.0 / (17.0 * 4.0)
    ai_v2 = 45.0 / (5.0 * 4.0)
    ai_v4 = 45.0 / (5.0 * 4.0)
    # v5 Flash Training: FLOPs = L^2*(12C+45), HBM bytes = 2*L^2*4 (1W R + 1R R) + negligible O(LC)
    ai_v5_tr = (12.0 * C_ref + 45.0) / 8.0
    # v5 Flash Inference: FLOPs = L^2*(3C+20), HBM bytes = 2*L*C*4
    ai_v5_inf = L_ref * (3.0 * C_ref + 20.0) / (8.0 * C_ref)

    ax.scatter([ai_v1], [r1024["gflops_v1_dp"]], s=80, zorder=5, label=f"v1 Global ({r1024['gflops_v1_dp']:.0f} GF/s)")
    ax.scatter([ai_v2], [r1024["gflops_v2_dp"]], s=80, zorder=5, label=f"v2 Shared Uncoal. ({r1024['gflops_v2_dp']:.0f} GF/s)")
    ax.scatter([ai_v4], [r1024["gflops_v4_dp"]], s=100, zorder=6, marker="D", label=f"v4 Tiled DP ({r1024['gflops_v4_dp']:.0f} GF/s)")
    ax.scatter([ai_v5_tr], [r1024["gflops_v5_tr"]], s=130, zorder=7, marker="*", label=f"v5 Flash Train ({r1024['gflops_v5_tr']:.0f} GF/s)")
    ax.scatter([ai_v5_inf], [r1024["gflops_v5_inf"]], s=100, zorder=7, marker="^", label=f"v5 Flash Inf ({r1024['gflops_v5_inf']:.0f} GF/s)")
    ax.set_xlabel("Arithmetic Intensity (FLOPs / Byte)")
    ax.set_ylabel("Achieved Performance (GFLOP/s)")
    ax.set_title(f"RTX 3090 Roofline Progression (L={L_ref}, B=64)")
    ax.legend(fontsize=7.8)

    fig.tight_layout()
    fig.savefig(results_dir / "fig3_roofline_batch.png")
    plt.close(fig)
    print(f"Saved plots in: {results_dir}")


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA GPU required to run benchmarks.")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    results_dir = Path(__file__).resolve().parents[1] / "results"
    results_dir.mkdir(exist_ok=True)

    len_rows, oss_name = run_length_scaling(results_dir)
    batch_rows = run_batch_scaling(results_dir)
    generate_plots(len_rows, batch_rows, oss_name, results_dir)
