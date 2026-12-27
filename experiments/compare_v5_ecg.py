"""Same data and initialization per seed, 12 epochs, alternating backend order."""
import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from train_timeseries import make_clinical_ecg_dataset, train_and_eval


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--centered", action="store_true", help="Compare v5-N and v5-A")
    args = parser.parse_args()
    filename = "ecg_v5_a.csv" if args.centered else "ecg_v5.csv"
    x, y, n = make_clinical_ecg_dataset(n_samples=1500, seq_len=512)
    train = DataLoader(TensorDataset(x[:1200], y[:1200]), batch_size=32, shuffle=True, drop_last=True)
    val = DataLoader(TensorDataset(x[1200:], y[1200:]), batch_size=32)
    folder = Path(__file__).resolve().parents[1] / "results"
    folder.mkdir(exist_ok=True)
    with (folder / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["seed", "metric", "epochs", "train_time_s", "val_acc", "peak_mem_mb"])
        writer.writeheader()
        for seed in range(3):
            methods = ["v5_norm", "v5_a"] if args.centered else ["v5_base", "v5_norm"]
            if seed % 2:
                methods.reverse()
            for metric in methods:
                r = train_and_eval(metric, train, val, 512, n, 16, 12, torch.device("cuda"), seed)
                writer.writerow(dict(seed=seed, **r))
                stream.flush()
                print(seed, r, flush=True)
