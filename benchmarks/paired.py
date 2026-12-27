"""Check the staged conclusions using a single .backward(), paired by input seed."""
from ablation import sd, ROOT, cache_variant
import torch, random, csv, statistics
torch.backends.cuda.matmul.allow_tf32=False
base=sd._get_cuda_ext()
control=cache_variant()
r=random.Random(301)
def step(x,y,backend):
    a,b=x.detach().requires_grad_(),y.detach().requires_grad_()
    out=sd.SoftDTWLoss(backend=backend,reduction='none')(a,b)
    out.sum().backward()
events=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
path=ROOT/'results'/'ablation'
path.mkdir(parents=True,exist_ok=True)
with (path/'paired.csv').open('w',newline='') as fp:
    w=csv.writer(fp)
    w.writerow(['seed','L','C','method','rep','ms','peak_MiB'])
    for seed in range(301,306):
        torch.manual_seed(seed)
        for L in (1024,2048):
            x,y=[torch.randn(64,L,16,device='cuda') for _ in range(2)]
            methods=['v4','v5','v5cache']
            r.shuffle(methods)
            for tag in methods:
                sd._EXT_CACHE=control if tag=='v5cache' else base
                backend='tiled' if tag=='v4' else 'flash'
                for _ in range(3):step(x,y,backend)
                torch.cuda.synchronize()
                times=[]
                for j in range(9):
                    torch.cuda.reset_peak_memory_stats()
                    before=torch.cuda.memory_allocated()
                    events[0].record()
                    step(x,y,backend)
                    events[1].record()
                    events[1].synchronize()
                    delta=(torch.cuda.max_memory_allocated()-before)/1048576
                    times.append(events[0].elapsed_time(events[1]))
                    w.writerow([seed,L,16,tag,j,times[-1],delta])
                print(seed,L,tag,statistics.median(times),delta)
                fp.flush()
print('PAIRED COMPLETE')
