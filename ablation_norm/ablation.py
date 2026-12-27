"""Run in a new output directory after python make_variants.py and python check.py."""
import torch,random,csv,statistics,sys
from pathlib import Path
from variants import operator
from reference import reference
from soft_dtw import pairwise_sq_euclidean as dist
import flash_softdtw
torch.backends.cuda.matmul.allow_tf32=False
modes=['base','renorm','local','push']
def sample(*sh):return torch.randn(*sh,device='cuda',dtype=torch.float32)
def inputs(seed,L):
    torch.manual_seed(seed)
    sample(4,35,16);sample(4,41,16)
    return sample(64,L,16),sample(64,L,16)
def methods(gamma):
    f={v+'_'+m:operator(v,m,gamma) for v in ['v4','v5'] for m in modes}
    f['Flash']=lambda x,y:flash_softdtw.soft_dtw(dist(x,y),gamma=gamma)
    return f
def check(seed,L,gamma,w):
    x,y=inputs(seed,L)
    ref=reference(x,y,gamma)
    x.requires_grad_();y.requires_grad_()
    prev={}
    for key,func in methods(gamma).items():
        z=func(x,y)
        got=(z.detach(),*torch.autograd.grad(z.sum(),(x,y)))
        for a in got: assert torch.isfinite(a).all()
        if key!='Flash':
            v=key[:2]
            if v not in prev:prev[v]=got[0]
            assert torch.equal(prev[v],got[0])
        errs=[]
        for a,b in zip(got,ref):
            diff=a.double()-b
            errs.extend([(diff.norm()/b.norm()).item(),diff.abs().max().item()])
        print(seed,L,gamma,key,'X=%.7f%% Y=%.7f%%'%(100*errs[2],100*errs[4]))
        w.writerow([seed,L,gamma,key,*errs])
def timing(L,w,seeds,rounds):
    funcs=methods(1.)
    rng=random.Random(20261224)
    a,b,c=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for seed in seeds:
        x,y=inputs(seed,L)
        x.requires_grad_();y.requires_grad_()
        def step(key):
            x.grad=y.grad=None
            torch.cuda.reset_peak_memory_stats()
            mem=torch.cuda.memory_allocated()
            a.record()
            z=funcs[key](x,y)
            b.record()
            z.sum().backward()
            c.record()
            c.synchronize()
            peak=(torch.cuda.max_memory_allocated()-mem)/2**20
            return [a.elapsed_time(c),a.elapsed_time(b),b.elapsed_time(c),peak]
        keys=list(funcs)
        for _ in range(3):
            rng.shuffle(keys)
            for key in keys:step(key)
        runs={key:[] for key in keys}
        for i in range(rounds):
            rng.shuffle(keys)
            for key in keys:
                t=step(key)
                w.writerow([seed,L,i,key,*t])
                runs[key].append(t[0])
        print('timing',L,seed,{key:round(statistics.median(v),3) for key,v in runs.items()})
if __name__=='__main__':
    print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),flash_softdtw.__version__)
    seeds=list(range(20261224,20261229))
    target=Path(sys.argv[2]);target.mkdir(exist_ok=True)
    if sys.argv[1]=='accuracy':
        cases=[(s,2048,1.) for s in seeds]+[(seeds[0],l,g) for l,g in [(512,1.),(1024,1.),(2048,.1),(2048,.01),(2048,2.)]]
        with open(target/'accuracy.csv','w',newline='') as f:
            w=csv.writer(f);w.writerow('seed L gamma method rel_f max_f rel_x max_x rel_y max_y'.split())
            for s,l,g in cases:
                check(s,l,g,w);f.flush()
    if sys.argv[1]=='timing':
        with open(target/'timing.csv','w',newline='') as f:
            w=csv.writer(f);w.writerow('seed L round method train_ms forward_ms backward_ms peak_MiB'.split())
            timing(2048,w,seeds,9);f.flush()
            for l in [512,1024]:
                timing(l,w,seeds[:2],9);f.flush()
