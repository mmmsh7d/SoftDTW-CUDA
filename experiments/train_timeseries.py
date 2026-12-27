"""
End-to-end time-series recognition training benchmark using Soft-DTW Prototype Classification.

Compares:
  1. Euclidean (MSE) prototype baseline -> fast, but accuracy drops under temporal warping / HRV
  2. Soft-DTW v0 (PyTorch loop)         -> accurate, but prohibitively slow
  3. Soft-DTW v1 (CUDA Global)          -> accurate + GPU parallel
  4. Soft-DTW v2 (CUDA Shared E+Q Roll) -> eliminates global E & cuts DP reads
  5. Soft-DTW v4 (32x32 Warp-Tiled)     -> 100% coalesced + warp shuffle (+ cuBLAS bmm)
  6. Soft-DTW v5 baseline (flash), normalized v5_norm and centered v5_a

Supported Datasets (`--dataset`):
  - `warped`       : Multi-class non-linearly warped waveform benchmark (arbitrary `--seq-len`)
  - `ecg_clinical` : 5-class physiological P-QRS-T ECG arrhythmia benchmark under heart-rate
                     variability & R-peak jitter (Normal, STEMI, T-Inversion, PVC, RBBB)
  - `ucr`          : Standard UCR Archive `.tsv` loader (`data/<NAME>_TRAIN.tsv`, auto-downloads
                     `ECG200` / `ItalyPowerDemand` if network is available on the host)
"""

from __future__ import annotations

import argparse
import io
import math
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soft_dtw import pairwise_sq_euclidean, soft_dtw_flash, soft_dtw_from_dist


def make_warped_timeseries_dataset(
    n_samples: int = 1200,
    seq_len: int = 128,
    n_classes: int = 4,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    t_base = torch.linspace(0.0, 1.0, seq_len)

    xs, ys = [], []
    for i in range(n_samples):
        cls = i % n_classes
        alpha = float(torch.empty(1).uniform_(0.45, 2.2, generator=gen).item())
        shift = float(torch.empty(1).uniform_(-0.18, 0.18, generator=gen).item())
        tau = torch.clamp(t_base.pow(alpha) + shift, 0.0, 1.0)

        if cls == 0:
            sig = torch.exp(-((tau - 0.5) / 0.07) ** 2)
        elif cls == 1:
            sig = 0.85 * torch.exp(-((tau - 0.32) / 0.06) ** 2) + 0.9 * torch.exp(-((tau - 0.68) / 0.06) ** 2)
        elif cls == 2:
            sig = torch.exp(-((tau - 0.35) / 0.07) ** 2) - 0.9 * torch.exp(-((tau - 0.65) / 0.07) ** 2)
        else:
            sig = torch.exp(-((tau - 0.5) / 0.14) ** 2) * torch.sin(2.0 * math.pi * 6.0 * tau)

        noise = 0.08 * torch.randn(seq_len, generator=gen)
        xs.append((sig + noise).unsqueeze(-1))
        ys.append(cls)

    X = torch.stack(xs, dim=0)
    Y = torch.tensor(ys, dtype=torch.long)
    perm = torch.randperm(n_samples, generator=gen)
    return X[perm], Y[perm]


def _gauss_wave(t: torch.Tensor, mu: float, sigma: float, amp: float) -> torch.Tensor:
    return amp * torch.exp(-0.5 * ((t - mu) / sigma) ** 2)


def make_clinical_ecg_dataset(
    n_samples: int = 1500,
    seq_len: int = 256,
    seed: int = 2026,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """
    5-class physiological P-QRS-T cardiac cycle arrhythmia benchmark (McSharry Gaussian
    morphology model) with realistic heart-rate variability (non-linear RR stretching),
    unaligned trigger jitter, and baseline wander:
      0: Normal Sinus Rhythm
      1: Anterior STEMI (elevated ST-segment plateau + hyperacute T)
      2: Myocardial Ischemia (deep symmetric T-wave inversion + ST depression)
      3: Premature Ventricular Contraction (wide bizarre QRS, absent P, discordant T)
      4: Right Bundle Branch Block (rsR' "M-shaped" split QRS complex)
    """
    n_classes = 5
    gen = torch.Generator().manual_seed(seed)
    t_base = torch.linspace(0.0, 1.0, seq_len)

    xs, ys = [], []
    for i in range(n_samples):
        cls = i % n_classes
        # Realistic heart-rate variability (rate scaling + non-linear systolic/diastolic warp + trigger jitter)
        hr_scale = float(torch.empty(1).uniform_(0.72, 1.38, generator=gen).item())
        nl_warp = float(torch.empty(1).uniform_(0.70, 1.45, generator=gen).item())
        jitter = float(torch.empty(1).uniform_(-0.16, 0.16, generator=gen).item())
        tau = torch.clamp(((t_base - 0.5) * hr_scale + 0.5).clamp(0.0, 1.0).pow(nl_warp) + jitter, 0.0, 1.0)

        if cls == 0:  # Normal Sinus P-QRS-T
            sig = (
                _gauss_wave(tau, 0.22, 0.032, 0.18)    # P
                + _gauss_wave(tau, 0.39, 0.012, -0.15) # Q
                + _gauss_wave(tau, 0.42, 0.015, 1.15)  # R
                + _gauss_wave(tau, 0.45, 0.014, -0.28) # S
                + _gauss_wave(tau, 0.66, 0.048, 0.34)  # T
            )
        elif cls == 1:  # STEMI (ST elevation + hyperacute T)
            sig = (
                _gauss_wave(tau, 0.22, 0.032, 0.16)
                + _gauss_wave(tau, 0.39, 0.012, -0.18)
                + _gauss_wave(tau, 0.42, 0.016, 1.05)
                + _gauss_wave(tau, 0.53, 0.055, 0.38)  # ST elevation plateau
                + _gauss_wave(tau, 0.65, 0.050, 0.52)  # tall T
            )
        elif cls == 2:  # Ischemia (ST depression + inverted T)
            sig = (
                _gauss_wave(tau, 0.22, 0.032, 0.18)
                + _gauss_wave(tau, 0.39, 0.012, -0.14)
                + _gauss_wave(tau, 0.42, 0.015, 1.10)
                + _gauss_wave(tau, 0.45, 0.014, -0.26)
                + _gauss_wave(tau, 0.54, 0.045, -0.14) # ST depression
                + _gauss_wave(tau, 0.67, 0.045, -0.42) # inverted T
            )
        elif cls == 3:  # PVC (no P wave, wide QRS, opposite T)
            sig = (
                _gauss_wave(tau, 0.40, 0.036, 1.05)    # wide premature QRS
                + _gauss_wave(tau, 0.47, 0.032, -0.55)
                + _gauss_wave(tau, 0.68, 0.060, -0.38) # discordant negative T
            )
        else:  # RBBB (M-shaped rsR' split QRS)
            sig = (
                _gauss_wave(tau, 0.21, 0.032, 0.17)
                + _gauss_wave(tau, 0.40, 0.013, 0.68)  # r
                + _gauss_wave(tau, 0.435, 0.013, -0.25)# s
                + _gauss_wave(tau, 0.475, 0.018, 0.96) # R'
                + _gauss_wave(tau, 0.68, 0.048, -0.20) # secondary T change
            )

        # Low-frequency respiration baseline wander + sensor EMG noise
        phase = float(torch.empty(1).uniform_(0.0, 2.0 * math.pi, generator=gen).item())
        wander = 0.06 * torch.sin(2.0 * math.pi * t_base + phase)
        noise = 0.06 * torch.randn(seq_len, generator=gen)
        xs.append((sig + wander + noise).unsqueeze(-1))
        ys.append(cls)

    X = torch.stack(xs, dim=0)
    Y = torch.tensor(ys, dtype=torch.long)
    perm = torch.randperm(n_samples, generator=gen)
    return X[perm], Y[perm], n_classes


def load_ucr_dataset(name: str, data_dir: Path, target_len: int | None = None):
    """Load UCR `.tsv` dataset from `data/`, attempting auto-download if missing."""
    data_dir.mkdir(parents=True, exist_ok=True)
    train_tsv = data_dir / f"{name}_TRAIN.tsv"
    test_tsv = data_dir / f"{name}_TEST.tsv"

    if not (train_tsv.exists() and test_tsv.exists()):
        url = f"https://www.timeseriesclassification.com/aeon-toolkit/{name}.zip"
        print(f"Attempting to download UCR dataset '{name}' from {url} ...")
        try:
            with urllib.request.urlopen(url, timeout=15) as resp:
                zbytes = resp.read()
            with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
                for member in zf.namelist():
                    if member.endswith(f"{name}_TRAIN.tsv") or member.endswith(f"{name}_TRAIN.txt"):
                        train_tsv.write_bytes(zf.read(member))
                    elif member.endswith(f"{name}_TEST.tsv") or member.endswith(f"{name}_TEST.txt"):
                        test_tsv.write_bytes(zf.read(member))
        except Exception as exc:
            raise RuntimeError(
                f"Could not download UCR '{name}' ({exc}). "
                f"Place {name}_TRAIN.tsv and {name}_TEST.tsv in {data_dir} or use `--dataset ecg_clinical`."
            ) from exc

    def _parse_tsv(p: Path):
        xs, ys = [], []
        for line in p.read_text().splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            ys.append(int(float(parts[0])))
            vals = [float(v) for v in parts[1:]]
            xs.append(vals)
        return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)

    X_tr, y_tr = _parse_tsv(train_tsv)
    X_te, y_te = _parse_tsv(test_tsv)
    classes = sorted(torch.unique(torch.cat([y_tr, y_te])).tolist())
    cmap = {c: idx for idx, c in enumerate(classes)}
    y_tr = torch.tensor([cmap[int(c)] for c in y_tr], dtype=torch.long)
    y_te = torch.tensor([cmap[int(c)] for c in y_te], dtype=torch.long)

    if target_len is not None and target_len != X_tr.size(1):
        X_tr = F.interpolate(X_tr.unsqueeze(1), size=target_len, mode="linear", align_corners=True).squeeze(1)
        X_te = F.interpolate(X_te.unsqueeze(1), size=target_len, mode="linear", align_corners=True).squeeze(1)

    return X_tr.unsqueeze(-1), y_tr, X_te.unsqueeze(-1), y_te, len(classes)


class TemporalPrototypeClassifier(nn.Module):
    """
    1D-CNN feature extractor + learnable temporal prototypes per class.
    Class logits = -distance(encoded_seq, class_prototype) / temperature.
    """

    def __init__(
        self,
        seq_len: int,
        n_classes: int,
        embed_dim: int = 16,
        metric: str = "v5_a",
        gamma: float = 0.5,
    ) -> None:
        super().__init__()
        self.metric = metric
        self.gamma = gamma
        self.n_classes = n_classes

        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv1d(16, embed_dim, kernel_size=5, padding=2),
        )
        self.prototypes = nn.Parameter(torch.randn(n_classes, seq_len, embed_dim) * 0.1)
        self.log_temp = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x.transpose(1, 2)).transpose(1, 2)  # [B, L, C]
        B, L, C = h.shape
        K = self.n_classes

        if self.metric == "euclidean":
            diff = h.unsqueeze(1) - self.prototypes.unsqueeze(0)  # [B, K, L, C]
            dists = (diff * diff).sum(dim=(2, 3))
        elif self.metric in ("flash", "v5_base", "v5_norm", "v5_a"):
            h_exp = h.unsqueeze(1).expand(B, K, L, C).reshape(B * K, L, C)
            p_exp = self.prototypes.unsqueeze(0).expand(B, K, L, C).reshape(B * K, L, C)
            dists = soft_dtw_flash(
                h_exp, p_exp, gamma=self.gamma,
                local_norm=self.metric == "v5_norm", centered=self.metric == "v5_a",
            ).view(B, K)
        else:
            h_exp = h.unsqueeze(1).expand(B, K, L, C).reshape(B * K, L, C)
            p_exp = self.prototypes.unsqueeze(0).expand(B, K, L, C).reshape(B * K, L, C)
            D = pairwise_sq_euclidean(h_exp, p_exp)
            dists = soft_dtw_from_dist(D, gamma=self.gamma, backend=self.metric).view(B, K)

        scale = torch.exp(-self.log_temp).clamp(0.1, 10.0)
        return -dists * scale


def train_and_eval(
    metric: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    seq_len: int,
    n_classes: int,
    embed_dim: int,
    epochs: int,
    device: torch.device,
    seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    model = TemporalPrototypeClassifier(
        seq_len=seq_len, n_classes=n_classes, embed_dim=embed_dim, metric=metric, gamma=0.5
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)

    # Warmup JIT / CUDA allocator for 1 step before timing
    xb0, yb0 = next(iter(train_loader))
    xb0, yb0 = xb0.to(device), yb0.to(device)
    F.cross_entropy(model(xb0), yb0).backward()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak_mem_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb).argmax(dim=-1)
            correct += int((preds == yb).sum().item())
            total += yb.size(0)
    acc = 100.0 * correct / total
    return {
        "metric": metric,
        "epochs": epochs,
        "train_time_s": elapsed,
        "val_acc": acc,
        "peak_mem_mb": peak_mem_mb,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="ecg_clinical",
                        choices=["warped", "ecg_clinical", "ucr"])
    parser.add_argument("--ucr-name", type=str, default="ECG200")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--embed-dim", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--include-pytorch-v0", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA GPU required.")
    device = torch.device("cuda")

    if args.dataset == "warped":
        X, Y = make_warped_timeseries_dataset(n_samples=1200, seq_len=args.seq_len, n_classes=4)
        n_classes = 4
        train_ds = TensorDataset(X[:960], Y[:960])
        val_ds = TensorDataset(X[960:], Y[960:])
    elif args.dataset == "ecg_clinical":
        X, Y, n_classes = make_clinical_ecg_dataset(n_samples=1500, seq_len=args.seq_len)
        train_ds = TensorDataset(X[:1200], Y[:1200])
        val_ds = TensorDataset(X[1200:], Y[1200:])
    else:
        data_dir = Path(__file__).resolve().parents[1] / "data"
        X_tr, y_tr, X_te, y_te, n_classes = load_ucr_dataset(args.ucr_name, data_dir, args.seq_len)
        args.seq_len = X_tr.size(1)
        train_ds = TensorDataset(X_tr, y_tr)
        val_ds = TensorDataset(X_te, y_te)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    print(
        f"GPU: {torch.cuda.get_device_name(0)} | Dataset: {args.dataset} (K={n_classes}) | "
        f"L={args.seq_len}, C={args.embed_dim}, B={args.batch_size}, epochs={args.epochs}"
    )
    print("-" * 86)

    results = {}
    for metric in ("euclidean", "global", "shared", "tiled", "flash", "v5_norm", "v5_a"):
        res = train_and_eval(
            metric, train_loader, val_loader, args.seq_len, n_classes, args.embed_dim, args.epochs, device
        )
        results[metric] = res
        speedup_str = (
            f"({results['global']['train_time_s']/res['train_time_s']:5.2f}x vs v1)"
            if "global" in results and metric != "euclidean"
            else ""
        )
        print(
            f"[{metric:>9}] Val Acc: {res['val_acc']:6.2f}% | "
            f"Train ({res['epochs']} ep): {res['train_time_s']:6.2f}s | "
            f"Peak Mem: {res['peak_mem_mb']:6.1f} MB {speedup_str}"
        )

    if args.include_pytorch_v0:
        res0 = train_and_eval(
            "pytorch", train_loader, val_loader, args.seq_len, n_classes, args.embed_dim, 1, device
        )
        print(
            f"[{'pytorch':>9}] (1 ep) Val Acc: {res0['val_acc']:6.2f}% | "
            f"1 Ep: {res0['train_time_s']:6.2f}s (est. {args.epochs} ep: {res0['train_time_s']*args.epochs:.1f}s)"
        )


if __name__ == "__main__":
    main()
