"""Offline assertions for the measurements accompanying the report."""
from pathlib import Path
import statistics as stat
import csv, math, collections
root=Path(__file__).resolve().parent/'results'
def read(filename):
    with (root/filename).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))
def collect(data,keys,col):
    result=collections.defaultdict(list)
    for row in data:
        x=float(row[col])
        assert math.isfinite(x)
        result[tuple(row[k] for k in keys.split())].append(x)
    return result
def assert_size(d,n,m):
    assert len(d)==n and all(len(x)==m for x in d.values())
a=read('ablation/timings.csv')
assert_size(collect(a,'L C method block','total_ms'),129,7)
for row in a:
    assert abs(float(row['forward_ms'])+float(row['backward_ms'])-float(row['total_ms']))<.001
    if row['method'] in ('v1','v2','v4'):
        assert abs(sum(float(row[k]) for k in ['dist_ms','dp_f_ms','dp_b_ms','xy_ms'])-float(row['total_ms']))<.001
e=read('ablation/equivalence.csv')
assert len(e)==11 and all(float(r[k])==0 for k in ('out_max_abs','gx_max_abs','gy_max_abs') for r in e)
p=read('ablation/paired.csv')
paired=collect(p,'L method seed','ms')
assert_size(paired,30,9)
for length in ('1024','2048'):
    times={k:[stat.median(paired[length,k,str(s)]) for s in range(301,306)] for k in ('v4','v5cache','v5')}
    deltas=[x-y for x,y in zip(times['v5'],times['v5cache'])]
    print('L',length,'median times', {k:round(stat.median(v),4) for k,v in times.items()},'median paired saving',round(stat.median(deltas),4))
    for row in p:
        if row['L']==length:
            exp={'v4':4*64*int(length)**2*4,'v5':64*(int(length)**2+2*16*int(length))*4}
            exp['v5cache']=exp['v5']+64*int(length)**2*4
            assert abs(float(row['peak_MiB'])-exp[row['method']]/1048576)<.01
s=read('ablation/stability.csv')
assert_size(collect(s,'gamma','v4_rel_E'),5,8)
for k in ['v4_rel_E','logQ_rel_E','logNorm_rel_E','linQ_rel_E','linNorm_rel_E','v5_rel_X']:
    z=collect(s,'gamma',k)[('0.0001',)]
    print(k,stat.median(z),max(z))
u=read('ablation/ecg200.csv')
acc=collect(u,'method','test_acc_pct')
assert_size(acc,5,5)
for k,v in acc.items():
    print(k,stat.mean(v),stat.stdev(v))
    if k!=('euclidean',):assert v==acc[('flash',)]
oss=read('bench_sota_comparison.csv')
assert len(oss)==35
def metric(key,col):
    return float(next(r for r in oss if r['L']=='2048' and r['method'].startswith(key))[col])
assert round(metric('torchdtw','train_ms')/metric('Ours v4','train_ms'),2)==4.89
assert round(100*(1-metric('Ours v5','train_mem_mb')/metric('Ours v4','train_mem_mb')),1)==74.6
print('Verified 903 staged runs, 270 full backward runs, 40 stability rows, 25 ECG200 runs, 35 comparison rows.')


runs=read('dec24/runs.csv')
assert len(runs)==1250
keys='L input mode method'
agg=read('dec24/medians.csv')
assert len(agg)==125
for col in ('ms','peak_MiB'):
    g=collect(runs,keys,col)
    assert_size(g,125,10)
    for x in agg:
        key=tuple(x[k] for k in keys.split())
        assert math.isclose(stat.median(g[key]),float(x[col]),abs_tol=1e-8)
def time_ms(k,mode='train',src='XY'):
    return float(next(t['ms'] for t in agg if (t['L'],t['input'],t['mode'],t['method'])==('2048',src,mode,k)))
assert round(time_ms('Flash')/time_ms('v4'),2)==2.04
assert round(time_ms('torchdtw')/time_ms('v4'),2)==4.89
assert round(time_ms('v1','infer')/time_ms('v5','infer'),2)==8.08
assert len(read('dec24/checks.csv'))==54
er={x['method']:float(x['rel_x']) for x in read('dec24/fp64.csv') if x['method']!='v3'}
assert er['v1-fp64']<8e-11
assert round(100*er['v4'],2)==3.94 and round(100*er['Flash'],2)==.23
print('Verified 1250 latency/memory measurements, 125 medians, 54 checks and FP64 comparison.')

# Integrated v5 regression vs the frozen ablation.
integrated=read('v5_integrated.csv')
ecg=read('ecg_v5.csv')
assert len(integrated)==10 and len(ecg)==6
with (root.parent/'ablation_norm/results/accuracy.csv').open(encoding="utf8") as f:
    expected={(r["seed"],r["method"]):r for r in csv.DictReader(f)
              if r["L"]=="2048" and r["gamma"]=="1.0"}
pairs=[]
for seed in range(20261224,20261229):
    by={r["method"]:r for r in integrated if int(r["seed"])==seed}
    for key,oldkey in [("v5_base","v5_base"),("v5_norm","v5_push")]:
        for field in ("rel_x","rel_y"):
            assert math.isclose(float(by[key][field]),float(expected[str(seed),oldkey][field]),abs_tol=1.e-12)
        assert round(float(by[key]["peak_MiB"]))==1040
    pairs.append(100*(float(by["v5_norm"]["median_ms"])/float(by["v5_base"]["median_ms"])-1))
assert round(stat.median(pairs),2)==3.50
for seed in range(3):
    by={r["metric"]:r for r in ecg if int(r["seed"])==seed}
    assert by["v5_base"]["val_acc"]==by["v5_norm"]["val_acc"]
    assert all(int(r["epochs"])==12 for r in by.values())
print("Verified both integrated backends against the five-seed ablation and three ECG pairs.")

# Check the public default and the two controls against the frozen forward ablation.
from benchmarks.summarize_v5_a import summarize
aliases = {"v5_a": "A", "v5_norm": "v5N", "Flash": "Flash"}
with (root.parent / "ablation_gamma/accuracy.csv").open(encoding="utf8") as f:
    frozen = {(int(r["seed"]), float(r["gamma"]), r["method"]): r for r in csv.DictReader(f)}
for r in read("v5_a/accuracy.csv"):
    original = frozen[int(r["seed"]), float(r["gamma"]), aliases[r["method"]]]
    for field in ("rel_f", "rel_x", "rel_y"):
        assert math.isclose(float(r[field]), float(original[field]), rel_tol=1e-9, abs_tol=1e-12)
summary = list(summarize())
saved = read("v5_a/summary.csv")
assert len(saved) == len(summary) == 15
for old, new in zip(saved, summary):
    assert old["method"] == new["method"]
    for k in new.keys() - {"method"}:
        assert math.isclose(float(old[k]), new[k], abs_tol=1e-10)
pairs = read("ecg_v5_a.csv")
assert len(pairs) == 6
for seed in range(3):
    runs = {r["metric"]: r for r in pairs if int(r["seed"]) == seed}
    assert runs.keys() == {"v5_norm", "v5_a"}
    assert runs["v5_norm"]["val_acc"] == runs["v5_a"]["val_acc"]
    for r in runs.values():
        assert int(r["epochs"]) == 12 and 0 <= float(r["val_acc"]) <= 100
        assert all(0 < float(r[k]) < math.inf for k in ("train_time_s", "peak_mem_mb"))
print("Verified v5-A, v5-N and Flash: 75 error records, 1350 timings, 15 summaries and 3 ECG pairs.")
