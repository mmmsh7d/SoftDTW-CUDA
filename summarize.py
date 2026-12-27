from pathlib import Path
import csv,collections,statistics
d=Path(__file__).resolve().parent/'results/dec24'
g=collections.defaultdict(list)
for r in csv.DictReader((d/'runs.csv').open()):
    g[int(r['L']),r['input'],r['mode'],r['method']].append(r)
with (d/'medians.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['L','input','mode','method','ms','peak_MiB'])
    for k,v in sorted(g.items()):
        assert len(v)==10
        w.writerow([*k,*(statistics.median(float(r[c]) for r in v) for c in ['ms','peak_MiB'])])
