"""Run from project root. Writes per-iteration and numerical checks to results/dec24."""
import os, sys, importlib, importlib.metadata as meta, random, statistics, csv
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
if os.environ.get('NUMBA_TOOLKIT'):
    old=os.environ['CUDA_HOME']
    os.environ['CUDA_HOME']=os.environ['NUMBA_TOOLKIT']
    from numba.cuda.cuda_paths import get_cuda_paths
    print("NVVM",get_cuda_paths()['nvvm'].info)
    os.environ['CUDA_HOME']=old
import torch, torchdtw, flash_softdtw
from soft_dtw import pairwise_sq_euclidean as dist,soft_dtw_from_dist as dp,SoftDTWLoss
for p,v in [('torchdtw','0.5.1'),('flash-softdtw-torch','0.1.0')]:
    print(p,meta.version(p))
    assert meta.version(p)==v
print(sys.version.split()[0],torch.__version__,torch.version.cuda,torch.cuda.get_device_name())
torch.backends.cuda.matmul.allow_tf32=False
torch.manual_seed(20261224)
rng=random.Random(20261224)
out=Path('results/dec24')
out.mkdir(exist_ok=True,parents=True)
ext={'torchdtw':lambda D:torchdtw.soft_dtw(D,gamma=1.),'Flash':lambda D:flash_softdtw.soft_dtw(D,gamma=1.)}
xy={f'v{i}':SoftDTWLoss(gamma=1.,backend=k,reduction='none') for i,k in enumerate(['global','shared','fused','tiled','flash'],1)}
xy.update({k:lambda x,y,f=f:f(dist(x,y)) for k,f in ext.items()})
if '--bgu' in sys.argv:
    for name in ('softdtw_cuda','sdtw_cuda_torch','softdtw_cuda_torch','sdtw'):
        try:m=importlib.import_module(name)
        except ImportError:continue
        cls=getattr(m,'SoftDTW',None) or getattr(m,'SoftDTWCuda',None)
        if cls:
            xy.update({'BGU-U':cls(gamma=1.,fused=False),'BGU-F':cls(gamma=1.,fused=True)})
            break
    assert 'BGU-F' in xy
kernels={**ext, 'v2':lambda D:dp(D,1.,'shared'),'v4':lambda D:dp(D,1.,'tiled')}
def sample(*shape):return torch.randn(*shape,device='cuda',dtype=torch.float32)
def check(x,y,writer):
    x=x.detach().requires_grad_()
    y=y.detach().requires_grad_()
    def calc(f):
        z=f(x,y).reshape(-1)
        assert z.numel()==len(x) and z.is_cuda
        return (z.detach(),*torch.autograd.grad(z.sum(),(x,y)))
    ref=calc(xy['v4'])
    for k,f in xy.items():
        got=calc(f) if k!='v3' else (f(x.detach(),y.detach()),)
        err=[]
        for u,v in zip(got,ref):
            assert torch.isfinite(u).all() and u.shape==v.shape
            err.extend([(u-v).abs().max().item(),((u-v).norm()/v.norm()).item()])
        print('check',x.shape[1],k,*(f'{q:.4g}' for q in err))
        writer.writerow([len(x),x.shape[1],y.shape[1],k,*err])
        assert err[1]<1e-3
def bench(group,funcs,args,L,train,w):
    inputs=tuple(u.detach().requires_grad_(train) for u in args)
    keys=[k for k in funcs if not (train and k=='v3')]
    runs={k:[] for k in keys}
    def step(k):
        with torch.set_grad_enabled(train):
            z=funcs[k](*inputs)
            if train: z.sum().backward()
        for a in inputs:a.grad=None
    a,b=[torch.cuda.Event(enable_timing=True) for i in range(2)]
    for k in keys:
        for _ in range(5):step(k)
    torch.cuda.synchronize()
    for i in range(10):
        rng.shuffle(keys)
        for k in keys:
            torch.cuda.reset_peak_memory_stats()
            mem=torch.cuda.memory_allocated()
            a.record()
            step(k)
            b.record()
            b.synchronize()
            ms=a.elapsed_time(b)
            peak=(torch.cuda.max_memory_allocated()-mem)/2**20
            runs[k].append(ms)
            w.writerow([64,L,16,group,'train' if train else 'infer',k,i,ms,peak])
    print('median',L,group,'train' if train else 'infer',{k:round(statistics.median(r),4) for k,r in runs.items()})
with open(out/'checks.csv','w',newline='') as c,open(out/'runs.csv','w',newline='') as r:
    w=csv.writer(r);v=csv.writer(c)
    v.writerow('B,M,N,method,max_f,rel_f,max_x,rel_x,max_y,rel_y'.split(','))
    w.writerow('B,L,C,input,mode,method,round,ms,peak_MiB'.split(','))
    check(sample(4,35,16),sample(4,41,16),v)
    for L in (2048,512,1024,256,128):
        x,y=sample(64,L,16),sample(64,L,16)
        check(x,y,v);c.flush()
        for mode in (False,True):
            bench('XY',xy,(x,y),L,mode,w);r.flush()
        D=dist(x,y)
        for mode in (False,True):
            bench('D',kernels,(D,),L,mode,w);r.flush()
        del x,y,D
print('DONE')
