import csv,statistics,math
from pathlib import Path
from statistics import median
from itertools import product
def read(p):
    with open(p+'.csv',encoding='utf8') as f:
        return [{k:(v if k=='method' else float(v)) for k,v in a.items()} for a in csv.DictReader(f)]
acc=read('accuracy')
t=read('timings')
diag=read('diagnostics')
keys=['v5N','A','B','C','Nat','Flash']
gs=[2.,1.,.1,.01,.001]
seeds=list(range(20261224,20261229))
def sub(rows,g,k):
    return sorted([x for x in rows if x['gamma']==g and x['method']==k],key=lambda x:x['seed'])
def med(rows,col):return median(x[col] for x in rows)
def write(p,r):
    with open(p+'.csv','w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=r[0].keys())
        w.writeheader()
        w.writerows(r)
def check():
    for x in acc+t+diag:
        assert all(math.isfinite(v) and v>=0 for k,v in x.items() if k!='method')
    assert len(t)==540 and len(acc)==150 and len(diag)==75
    for g in gs:
        for k in ['v5N','A']:
            for a,b in zip(sub(acc,g,k),sub(diag,g,k)):
                assert a['seed']==b['seed'] and abs(a['rel_x']-b['rel_x'])<1.e-10
check()
summary=[]
for g,k in product(gs,keys):
    a=sub(acc,g,k)
    assert [r['seed'] for r in a]==seeds
    tr=[r for r in sub(t,g,k) if r['train']]
    nf=[r for r in sub(t,g,k) if not r['train']]
    for batch in [tr,nf]:assert sorted(x['iteration'] for x in batch)==list(range(9))
    q1,_,q3=statistics.quantiles([r['total_ms'] for r in tr],n=4,method='inclusive')
    m=dict(gamma=g,method=k,rel_f=med(a,'rel_f'),rel_x=med(a,'rel_x'),rel_x_min=min(u['rel_x'] for u in a),rel_x_max=max(u['rel_x'] for u in a),
        beats_flash_x=sum(u['rel_x']<v['rel_x'] for u,v in zip(a,sub(acc,g,'Flash'))),
        train_forward_ms=med(tr,'forward_ms'),train_ms=med(tr,'total_ms'),train_q1_ms=q1,train_q3_ms=q3,train_peak_MiB=med(tr,'peak_MiB'),infer_ms=med(nf,'total_ms'),infer_peak_MiB=med(nf,'peak_MiB'))
    summary.append(m)
    print(f"{g:6} {k:6} f {m['rel_f']:.3g} X {100*m['rel_x']:.6f}% ({m['beats_flash_x']}) train {m['train_ms']:.2f} [{q1:.2f},{q3:.2f}] {m['train_peak_MiB']:.2f} infer {m['infer_ms']:.2f} {m['infer_peak_MiB']:.2f}")
write('summary',summary)
dd=[]
for g,k in product(gs,['v5N','A','C_round_once']):
    r=sub(diag,g,k)
    assert [v['seed'] for v in r]==seeds
    dd.append(dict(gamma=g,method=k,rel_x=med(r,'rel_x'),rel_x_to_C=med(r,'vs_C')))
    print(g,k,med(r,'rel_x'),med(r,'vs_C'))
write('diagnostic_summary',dd)


cross=read('crosscheck')
assert len(cross)==50
for g,k in product(gs,['shift_only','restore_only']):
    rows=sub(cross,g,k)
    assert [v['seed'] for v in rows]==seeds
    assert all(math.isfinite(t) and t>=0 for r in rows for n,t in r.items() if n!='method')
    print('Table 9', g,k,med(rows,'rel_f'),med(rows,'rel_x'))
print('Verified main accuracy, timing, state rounding and formula ablations.')
