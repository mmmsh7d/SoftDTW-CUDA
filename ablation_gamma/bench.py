"""Run from this folder after python build.py and python cases.py."""
from cases import *
import math,random,sys,csv,time,os,statistics,importlib.metadata as meta
from pathlib import Path
sys.path.insert(0,str(Path("build").resolve()))
import gamma_sdtw as ext
import flash_softdtw
from soft_dtw import pairwise_sq_euclidean as distance
from reference import reference
print('versions',torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0),meta.version('flash-softdtw-torch'))
assert meta.version('flash-softdtw-torch')=='0.1.0'
keys=['v5N','A','B','C','Nat','Flash']
def scale(k,g):return {'B':math.log(2),'Nat':1.}.get(k,1./g)
class Func(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,y,g,k,train):
        z,r=getattr(ext,'f_'+k)(x,y,g,train)
        if train:
            ctx.save_for_backward(x,y,r)
            ctx.inv=scale(k,g)
        return z
    @staticmethod
    def backward(ctx,go):
        x,y,r=ctx.saved_tensors
        b=ext.b_double if r.dtype==torch.float64 else ext.b_float
        gx,gy=b(x,y,r,go.float().contiguous(),1./ctx.inv,True,True)
        return gx,gy,None,None,None
def run(k,x,y,g):
    if k=='Flash':return flash_softdtw.soft_dtw(distance(x,y),gamma=g)
    return Func.apply(x,y,g,k,torch.is_grad_enabled())
def calc(k,x,y,g):
    z=run(k,x,y,g)
    return (z.detach(),*torch.autograd.grad(z.sum(),(x,y)))
def errors(vals,ref):
    result=[]
    for a,b in zip(vals,ref):
        d=a.double()-b
        result.extend([(d.norm()/b.norm()).item(),d.abs().max().item()])
    assert len(result)==6 and all(math.isfinite(v) for v in result)
    return result
def smoke():
    x,y=inputs(12,67,3)
    x.requires_grad_();y.requires_grad_()
    for g in [1.,.1,.01,.001,2.]:
        ref=reference(x,y,g)
        for k in keys:
            got=calc(k,x,y,g)
            with torch.no_grad(): z=run(k,x,y,g)
            err=errors(got,ref)
            print('smoke',g,k,*err[::2])
            assert torch.allclose(z,got[0],rtol=1e-5,atol=1e-5)
            assert err[0]<1e-4 and max(err[2],err[4])<.05
def writer(path,head):
    f=open(path+'.csv','w',newline='',buffering=1)
    w=csv.writer(f)
    w.writerow(head.split())
    return f,w
def accuracy():
    f,w=writer('accuracy','seed gamma method rel_f max_f rel_x max_x rel_y max_y')
    for seed in seeds:
        x,y=inputs(seed)
        x.requires_grad_();y.requires_grad_()
        for g in gammas:
            path=Path(f'refs/{seed}_{g}.pt')
            for i in range(300):
                if path.exists():break
                time.sleep(1)
            ref=torch.load(path,map_location='cuda',weights_only=True)
            for k in keys:
                err=errors(calc(k,x,y,g),ref)
                w.writerow([seed,g,k,*err])
                print('accuracy',seed,g,k,*err[::2])
    f.close()
def measure():
    rng=random.Random(3245)
    f,w=writer('timings','seed gamma method train iteration forward_ms total_ms peak_MiB')
    a,b,c=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for train in [True,False]:
        x,y=inputs(seeds[0])
        x.requires_grad_(train);y.requires_grad_(train)
        with torch.set_grad_enabled(train):
            def step(k,g):
                z=run(k,x,y,g)
                b.record()
                if train:z.sum().backward()
            for k in keys:
                for _ in range(3):
                    step(k,1.)
                    x.grad=y.grad=None
            torch.cuda.synchronize()
            for j in range(9):
                sweep=list(gammas);rng.shuffle(sweep)
                for g in sweep:
                    order=keys.copy();rng.shuffle(order)
                    for k in order:
                        torch.cuda.reset_peak_memory_stats()
                        m=torch.cuda.memory_allocated()
                        a.record()
                        step(k,g)
                        c.record();c.synchronize()
                        peak=(torch.cuda.max_memory_allocated()-m)/2**20
                        w.writerow([seeds[0],g,k,int(train),j,a.elapsed_time(b),a.elapsed_time(c),peak])
                        x.grad=y.grad=None
                print('timed',train,j,time.time())
    f.close()
if __name__=='__main__':
    smoke()
    if 'time' not in sys.argv:accuracy()
    if 'acc' not in sys.argv:measure()
