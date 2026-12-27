"""Offline summary and consistency checks. No CUDA, PyTorch or pandas required."""
from pathlib import Path
import statistics as stat,csv,math,collections,sys
root=Path(__file__).resolve().parent
d=root/'results'
def read(file):
    with file.open(encoding='utf8') as f:return list(csv.DictReader(f))
def dump(file,rows):
    with (d/file).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def med(s):return stat.median(s)
def num(rows,k):return [float(r[k]) for r in rows]
checks=read(root/'validation.csv')
A=read(d/'accuracy.csv')
T=read(d/'timing.csv')
assert (len(checks),len(A),len(T))==(64,90,729)
assert max(max(num(checks,k)) for k in ('max_out','max_dx','max_dy'))<1e-7
assert all(math.isfinite(float(v)) for r in A+T for k,v in r.items() if k!='method')
methods=list(dict.fromkeys(r['method'] for r in A))
assert len(methods)==9
out=[];paired=[]
for L in ('2048','1024','512'):
    seeds=sorted({t['seed'] for t in T if t['L']==L})
    for m in methods:
        a=[r for r in A if r['L']==L and r['gamma']=='1.0' and r['method']==m]
        vals=[]
        for seed in seeds:
            g=[t for t in T if t['L']==L and t['seed']==seed and t['method']==m]
            assert len(g)==9 and set(num(g,'round'))==set(range(9))
            vals.append({k:med(num(g,k)) for k in ['train_ms','forward_ms','backward_ms','peak_MiB']})
            base=[t for t in T if t['L']==L and t['seed']==seed and t['method']==m[:2]+'_base']
            if base:
                ratio=100*(vals[-1]['train_ms']/med(num(base,'train_ms'))-1)
                paired.append(dict(L=L,method=m,seed=seed,delta_percent=ratio,**vals[-1]))
        v=dict(L=L,method=m,acc_seeds=len(a),timing_seeds=len(seeds),**{k:med(num(vals,k)) for k in vals[0]})
        v.update({k:med(num(a,k)) for k in ['rel_x','rel_y','rel_f']})
        v['rel_x_min']=min(num(a,'rel_x'));v['rel_x_max']=max(num(a,'rel_x'))
        ratios=[r['delta_percent'] for r in paired if r['L']==L and r['method']==m]
        if ratios:
            print(L,m,'X %.5f%% Y %.5f%%, total %.3f, bwd %.3f, MiB %.1f, delta %.2f%% [%.2f, %.2f]'%(v['rel_x']*100,v['rel_y']*100,v['train_ms'],v['backward_ms'],v['peak_MiB'],med(ratios),min(ratios),max(ratios)))
        else:print(v)
        v['paired_delta_pct']=med(ratios) if ratios else ''
        out.append(v)
for r in A:
    if r['method']=='Flash' or r['method'].endswith('base'):continue
    ref=next(t for t in A if (t['L'],t['seed'],t['gamma'],t['method'])==(r['L'],r['seed'],r['gamma'],r['method'][:2]+'_base'))
    assert ref['rel_f']==r['rel_f']
    for k in ['rel_x','rel_y']: assert float(r[k])<float(ref[k])
dump('summary.csv',out)
dump('paired.csv',paired)
print('All checks passed')
