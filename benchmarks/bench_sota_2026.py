"""
Rigorous head-to-head benchmark against BOTH legacy and 2025-2026 SOTA GPU Soft-DTW libraries.

Evaluates whichever open-source packages are installed in the Python environment alongside
our CUDA C++ kernels (`v2` Shared, `v4` Warp-Tiled + cuBLAS, `v5` Tiled-Fused):

  1. `pysdtw` (2021-2023, Numba CUDA, Maghoumi fork):
       `pip install pysdtw numba`
  2. `sdtw-cuda-torch` / `softdtw-cuda-torch` (arXiv:2602.17206, Feb 2026, BGU-CS-VIL, Numba CUDA):
       `pip install softdtw-cuda-torch`  (or `pip install git+https://github.com/BGU-CS-VIL/sdtw-cuda-torch.git`)
       Tests BOTH its Unfused mode and its Fused (on-the-fly distance) mode!
  3. `torchdtw` (arXiv:2505.02692, 2025-2026, bootphon/ENS Paris, C++/CUDA 3-diagonal shared memory):
       `pip install torchdtw`
  4. `flash-softdtw` / `flash_softdtw` (2025-2026 open-source C++/CUDA strip/wheel packages, if installed):
       `pip install flash-softdtw`

Outputs:
  - Clean terminal comparison table (Training Fwd+Bwd ms, Inference Fwd ms, Peak Memory MB)
  - `results/bench_sota_comparison.csv`
"""

from __future__ import annotations

import csv
import importlib
import statistics
import sys
from pathlib import Path
from typing import Callable, Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soft_dtw import (
    SoftDTWLoss,
    pairwise_sq_euclidean,
    soft_dtw_from_dist,
    soft_dtw_tiled_fused,
)


def cuda_time_ms(fn: Callable[[], None], warmup: int = 4, iters: int = 15) -> tuple[float, float]:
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


def discover_external_competitors(gamma: float = 1.0) -> list[tuple[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]]:
    """Auto-discover installed external Soft-DTW GPU libraries without failing if optional packages are absent."""
    competitors: list[tuple[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]] = []

    # 1. Legacy mainstream: pysdtw (Numba CUDA)
    try:
        import pysdtw  # type: ignore
        sdtw_legacy = pysdtw.SoftDTW(use_cuda=True, gamma=gamma)
        competitors.append(("pysdtw (2023 Numba)", lambda x, y, m=sdtw_legacy: m(x, y)))
    except Exception:
        pass

    # 2. Feb 2026 arXiv:2602.17206 (BGU-CS-VIL/sdtw-cuda-torch)
    for mod_name in ("softdtw_cuda", "sdtw_cuda_torch", "softdtw_cuda_torch", "sdtw"):
        try:
            mod = importlib.import_module(mod_name)
            cls = getattr(mod, "SoftDTW", None) or getattr(mod, "SoftDTWCuda", None)
            if cls is not None:
                # Inspect constructor signature for fused vs unfused toggle
                import inspect
                sig = inspect.signature(cls.__init__)
                if "fused" in sig.parameters:
                    m_unfused = cls(gamma=gamma, fused=False)
                    m_fused = cls(gamma=gamma, fused=True)
                    competitors.append(("BGU-2026 Unfused (Numba)", lambda x, y, m=m_unfused: m(x, y)))
                    competitors.append(("BGU-2026 Fused (Numba)", lambda x, y, m=m_fused: m(x, y)))
                elif "use_cuda" in sig.parameters:
                    m_bgu = cls(use_cuda=True, gamma=gamma)
                    competitors.append(("BGU-2026 SoftDTW", lambda x, y, m=m_bgu: m(x, y)))
                else:
                    m_bgu = cls(gamma=gamma)
                    competitors.append(("BGU-2026 SoftDTW", lambda x, y, m=m_bgu: m(x, y)))
                break
        except Exception:
            continue

    # 3. 2025-2026 bootphon/torchdtw (C++/CUDA 3-diagonal shared memory, arXiv:2505.02692)
    try:
        import torchdtw  # type: ignore
        if hasattr(torchdtw, "soft_dtw"):
            competitors.append((
                "torchdtw (C++ 3-Diag)",
                lambda x, y: torchdtw.soft_dtw(pairwise_sq_euclidean(x, y), gamma=gamma),
            ))
    except Exception:
        pass

    # 4. 2025-2026 flash_softdtw (if installed on host)
    for mod_name in ("flash_softdtw", "flash_softdtw_torch"):
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "SoftDTW"):
                m_fs = mod.SoftDTW(gamma=gamma)
                competitors.append((f"{mod_name} (OSS C++)", lambda x, y, m=m_fs: m(x, y)))
                break
            elif hasattr(mod, "soft_dtw"):
                competitors.append((f"{mod_name} (OSS C++)", lambda x, y, fn=mod.soft_dtw: fn(x, y, gamma=gamma)))
                break
        except Exception:
            continue

    return competitors


def main():
    if not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA GPU required.")
    device = torch.device("cuda")
    gamma = 1.0
    B, C = 64, 16
    lengths = [128, 256, 512, 1024, 2048]

    ext_competitors = discover_external_competitors(gamma=gamma)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    if ext_competitors:
        print("Discovered external libraries:", ", ".join(name for name, _ in ext_competitors))
    else:
        print(
            "NOTE: No external Soft-DTW libraries currently installed.\n"
            "To compare against 2023-2026 open-source packages on 3090, you can install any of:\n"
            "  pip install pysdtw numba\n"
            "  pip install git+https://github.com/BGU-CS-VIL/sdtw-cuda-torch.git\n"
            "  pip install torchdtw"
        )

    methods: list[tuple[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]] = [
        *ext_competitors,
        ("Ours v2 (Shared 3-Diag + cuBLAS)", SoftDTWLoss(gamma=gamma, backend="shared", reduction="none")),
        ("Ours v4 (32x32 Warp-Tiled + cuBLAS)", SoftDTWLoss(gamma=gamma, backend="tiled", reduction="none")),
        ("Ours v5 (32x32 Tiled-Fused)", SoftDTWLoss(gamma=gamma, backend="tiled_fused", reduction="none")),
    ]

    results_dir = Path(__file__).resolve().parents[1] / "results"
    results_dir.mkdir(exist_ok=True)
    all_rows = []

    print(f"\n=== Honest Head-to-Head Comparison (B={B}, C={C}, FP32) ===")
    print(f"{'L':>5} | {'Method':<36} | {'Train Fwd+Bwd':>14} | {'Train Mem':>10} | {'Infer Fwd':>11} | {'Infer Mem':>10}")
    print("-" * 102)

    torch.manual_seed(2026)
    for L in lengths:
        x = torch.randn(B, L, C, device=device, dtype=torch.float32)
        y = torch.randn(B, L, C, device=device, dtype=torch.float32)

        for name, fn in methods:
            try:
                def _train_step():
                    xg = x.detach().requires_grad_(True)
                    yg = y.detach().requires_grad_(True)
                    out = fn(xg, yg)
                    out.sum().backward()

                t_tr, mem_tr = cuda_time_ms(_train_step, warmup=2, iters=10)
                tr_str = f"{t_tr:11.2f} ms"
                mem_tr_str = f"{mem_tr:7.1f} MB"
            except Exception as exc:
                t_tr, mem_tr = float("nan"), float("nan")
                print(f"  Training unavailable for {name}, L={L}: {exc}")
                tr_str = f"FAIL ({type(exc).__name__[:6]})"
                mem_tr_str = "       N/A"

            try:
                def _inf_step():
                    with torch.no_grad():
                        _ = fn(x, y)

                t_inf, mem_inf = cuda_time_ms(_inf_step, warmup=2, iters=10)
                inf_str = f"{t_inf:8.2f} ms"
                mem_inf_str = f"{mem_inf:7.1f} MB"
            except Exception as exc:
                print(f"  Inference unavailable for {name}, L={L}: {exc}")
                t_inf, mem_inf = float("nan"), float("nan")
                inf_str = "       FAIL"
                mem_inf_str = "       N/A"

            print(f"{L:5d} | {name:<36} | {tr_str:>14} | {mem_tr_str:>10} | {inf_str:>11} | {mem_inf_str:>10}")
            all_rows.append({
                "B": B, "L": L, "C": C,
                "method": name,
                "train_ms": t_tr,
                "train_mem_mb": mem_tr,
                "infer_ms": t_inf,
                "infer_mem_mb": mem_inf,
            })
        print("-" * 102)

    csv_path = results_dir / "bench_sota_comparison.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
