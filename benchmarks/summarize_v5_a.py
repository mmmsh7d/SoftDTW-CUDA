"""Check the integrated benchmark records and summarize paired seed medians (CPU only)."""
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results" / "v5_a"
METHODS = ("v5_norm", "v5_a", "Flash")
GAMMAS = (2.0, 1.0, 0.1, 0.01, 0.001)
SEEDS = range(20261224, 20261229)


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def key(row):
    return int(row["seed"]), float(row["gamma"]), row["method"]


def summarize():
    accuracy = read(RESULTS / "accuracy.csv")
    timings = read(RESULTS / "timings.csv")
    assert len(accuracy) == 75 and len(timings) == 1350
    by_case = {key(r): r for r in accuracy}
    groups = defaultdict(list)
    for row in timings:
        assert float(row["peak_MiB"]) >= 0 and 0 < float(row["ms"]) < math.inf
        groups[key(row), int(row["train"])].append(row)
    for group in groups.values():
        assert sorted(int(r["iteration"]) for r in group) == list(range(9))

    def med(rows, field):
        values = [float(r[field]) for r in rows]
        assert all(math.isfinite(v) and v >= 0 for v in values)
        return statistics.median(values)

    for g in GAMMAS:
        def training(seed, method):
            return med(groups[(seed, g, method), 1], "ms")

        for k in METHODS:
            keys = [(seed, g, k) for seed in SEEDS]
            row = dict(gamma=g, method=k)
            for field in ("rel_f", "rel_x", "rel_y"):
                row[field] = med([by_case[t] for t in keys], field)
            for train, mode in [(1, "train"), (0, "infer")]:
                row[mode + "_ms"] = statistics.median(med(groups[t, train], "ms") for t in keys)
                row[mode + "_MiB"] = max(float(r["peak_MiB"]) for t in keys for r in groups[t, train])
            row["paired_train_delta_pct_vs_norm"] = statistics.median(
                100 * (training(s, k) / training(s, "v5_norm") - 1) for s in SEEDS
            )
            yield row


if __name__ == "__main__":
    rows = list(summarize())
    with (RESULTS / "summary.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(row)
            print("{gamma:g} {method:8} f={rel_f:.3g} X={rel_x:.5%} train={train_ms:.2f} ms "
                  "infer={infer_ms:.2f} ms peak={train_MiB:.2f} MiB delta={paired_train_delta_pct_vs_norm:+.2f}%".format(**row))
