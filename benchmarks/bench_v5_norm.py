"""Paired RTX 3090 experiment for the two integrated v5 backends.
Run python benchmarks/bench_v5_norm.py from the project root.
"""
import csv
import random
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soft_dtw import SoftDTWLoss
from norm_reference import reference


def run():
    torch.backends.cuda.matmul.allow_tf32 = False
    ops = {k: SoftDTWLoss(backend=k, reduction="none") for k in ("v5_base", "v5_norm")}
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    rng = random.Random(20261224)
    path = ROOT / "results" / "v5_integrated.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("seed method rel_x rel_y median_ms peak_MiB".split())
        for seed in range(20261224, 20261229):
            torch.manual_seed(seed)
            def draw(*dims):
                return torch.randn(*dims, device="cuda", dtype=torch.float32)
            draw(4, 35, 16)
            draw(4, 41, 16)
            x, y = draw(64, 2048, 16), draw(64, 2048, 16)
            # FP64 DP is independent across examples. Bound its scratch memory.
            chunks = [reference(a, b) for a, b in zip(x.split(8), y.split(8))]
            ref = tuple(torch.cat(parts) for parts in zip(*chunks))
            del chunks
            x.requires_grad_()
            y.requires_grad_()
            errors = {}
            for name, fn in ops.items():
                z = fn(x, y)
                if name == "v5_base":
                    expected = z.detach()
                else:
                    assert torch.equal(expected, z)
                grads = torch.autograd.grad(z.sum(), (x, y))
                errors[name] = [((g.double() - r).norm() / r.norm()).item()
                                for g, r in zip(grads, ref[1:])]
            del ref, grads, z
            assert all(a < b for a, b in zip(errors["v5_norm"], errors["v5_base"]))
            timings = {k: [] for k in ops}
            peaks = {k: [] for k in ops}
            order = list(ops)
            for i in range(12):
                rng.shuffle(order)
                for name in order:
                    x.grad = y.grad = None
                    torch.cuda.reset_peak_memory_stats()
                    initial = torch.cuda.memory_allocated()
                    events[0].record()
                    ops[name](x, y).sum().backward()
                    events[1].record()
                    events[1].synchronize()
                    if i >= 3:
                        timings[name].append(events[0].elapsed_time(events[1]))
                        peaks[name].append((torch.cuda.max_memory_allocated() - initial) / 2**20)
            for name in ops:
                row = [seed, name, *errors[name], statistics.median(timings[name]), max(peaks[name])]
                writer.writerow(row)
                print(*row, flush=True)


if __name__ == "__main__":
    run()
