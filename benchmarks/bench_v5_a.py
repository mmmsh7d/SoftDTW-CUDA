"""Paired end-to-end accuracy, latency and memory check of integrated v5-A."""
import argparse
import csv
import math
import random
import sys
from importlib.metadata import version
from pathlib import Path

import torch
import flash_softdtw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soft_dtw import SoftDTWLoss, pairwise_sq_euclidean
from norm_reference import reference
from ablation_gamma.cases import inputs, gammas, seeds


def methods(gamma):
    default = SoftDTWLoss(gamma=gamma, reduction="none")
    assert default.backend == "v5_a"
    return {
        "v5_a": default,
        "v5_norm": SoftDTWLoss(gamma=gamma, backend="v5_norm", reduction="none"),
        "Flash": lambda x, y: flash_softdtw.soft_dtw(pairwise_sq_euclidean(x, y), gamma=gamma),
    }


def accuracy(ops, x, y, ref):
    for name, op in ops.items():
        z = op(x, y)
        grads = torch.autograd.grad(z.sum(), (x, y))
        with torch.no_grad():
            torch.testing.assert_close(op(x, y), z, rtol=2e-6, atol=1e-5)
            errors = [((a.double() - b).norm() / b.norm()).item()
                      for a, b in zip((z, *grads), ref)]
        assert all(map(math.isfinite, errors))
        yield name, errors


def measure(ops, x, y, train, rng):
    order = list(ops)
    begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    with torch.set_grad_enabled(train):
        for iteration in range(-3, 9):
            rng.shuffle(order)
            for name in order:
                x.grad = y.grad = None
                torch.cuda.reset_peak_memory_stats()
                initial = torch.cuda.memory_allocated()
                begin.record()
                z = ops[name](x, y)
                if train:
                    z.sum().backward()
                end.record()
                end.synchronize()
                peak = (torch.cuda.max_memory_allocated() - initial) / 2**20
                del z
                if iteration >= 0:
                    yield name, int(train), iteration, begin.elapsed_time(end), peak
    x.grad = y.grad = None


def run(ref_dir):
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda,
          "flash-softdtw-torch", version("flash-softdtw-torch"))
    rng = random.Random(20261224)
    dest = ROOT / "results" / "v5_a"
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / "accuracy.csv").open("w", newline="") as af, \
            (dest / "timings.csv").open("w", newline="") as tf:
        acc, times = csv.writer(af), csv.writer(tf)
        acc.writerow("seed gamma method rel_f rel_x rel_y".split())
        times.writerow("seed gamma method train iteration ms peak_MiB".split())
        for seed in seeds:
            x, y = inputs(seed)
            order = list(gammas)
            rng.shuffle(order)
            for gamma in order:
                if ref_dir is None:
                    ref = reference(x.detach(), y.detach(), gamma)
                else:
                    ref = torch.load(ref_dir / f"{seed}_{gamma}.pt", weights_only=True,
                                     map_location="cuda")
                x.requires_grad_()
                y.requires_grad_()
                ops = methods(gamma)
                for name, errs in accuracy(ops, x, y, ref):
                    acc.writerow([seed, gamma, name, *errs])
                    print(seed, gamma, name, *errs, flush=True)
                del ref
                af.flush()
                for train in (True, False):
                    for record in measure(ops, x, y, train, rng):
                        times.writerow([seed, gamma, *record])
                tf.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref-dir", type=Path, help="Optional FP64 cache from ablation_gamma/cases.py")
    run(parser.parse_args().ref_dir)
