"""Controlled v5 cache toggle, channel sweep and staged timings. Run from the project root."""
from pathlib import Path
import sys, csv, statistics as stat, os, subprocess, random, hashlib
import torch
from torch.utils.cpp_extension import load
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import soft_dtw as sd

def cache_variant():
    # Experimental only. Allocate [2,B,M,N] instead of [B,M,N].
    # R remains in plane 0. D uses plane 1 in row-major order.
    src=(ROOT/'csrc/soft_dtw_kernels.cu').read_text()
    def replace_once(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    replace_once('auto R = save_R ? torch::empty({B, M, N}, X.options())',
                 'auto R = save_R ? torch::empty({2, B, M, N}, X.options())')
    marker='// 2. Register-level warp-shuffle anti-diagonal wavefront inside 32x32 tile'
    loc=src.index(marker,src.index('__global__ void soft_dtw_forward_flash_kernel'))
    src=src[:loc]+'''if constexpr (SAVE_R) {
                scalar_t* saved = R + (static_cast<size_t>(gridDim.x) + b) * M * N;
                for (int r = 0; r < tile_h; ++r)
                    if (lane < tile_w) saved[(r0+r)*N+c0+lane] = wtile[r*32+lane];
                __syncwarp();
            }
            '''+src[loc:]
    start=src.index('// 1. Recompute D_tile[32][32]')
    end=src.index('\n            }',start)  # Preserve the closing brace of if constexpr (!LocalNorm).
    src=src[:start]+'''// Reload the distances produced by the same forward microkernel.
            const scalar_t* saved = R + (static_cast<size_t>(gridDim.x) + b) * M * N;
            for (int r = 0; r < tile_h; ++r)
                if (lane < tile_w) D_tile[r*32+lane] = saved[(r0+r)*N+c0+lane];
            __syncwarp();
            '''+src[end:]
    dest=ROOT/'build_cache_control'
    dest.mkdir(exist_ok=True)
    path=dest/'control.cu'
    path.write_text(src)
    print('control source sha256',hashlib.sha256(src.encode()).hexdigest())
    return load(name='soft_dtw_save_d_control',sources=[str(path)],build_directory=str(dest),
                extra_cflags=['-O3'],extra_cuda_cflags=['-O3','-std=c++17'],verbose=False)

def toggle(method):
    sd._EXT_CACHE=control if method=='v5cache' else base

def compare(x,y):
    def grads(name):
        toggle(name)
        a,b=x.detach().requires_grad_(),y.detach().requires_grad_()
        z=sd.soft_dtw_flash(a,b)
        return (z.detach(),*torch.autograd.grad(z.sum(),(a,b)))
    g=grads('v5')
    h=grads('v5cache')
    errs=[(a-b).abs().max().item() for a,b in zip(g,h)]
    for a,b in zip(g,h):
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        torch.testing.assert_close(a,b,atol=1e-8 if a.dtype==torch.float64 else 1e-4,rtol=1e-5)
    print('cache-v5 max_abs',tuple(x.shape),tuple(y.shape),x.dtype,errs)
    return errs

def timed(method,x,y,events):
    toggle(method)
    a,b=x.detach().requires_grad_(),y.detach().requires_grad_()
    torch.cuda.synchronize()
    baseline=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    events[0].record()
    if method in ('v5','v5cache'):
        z=sd.soft_dtw_flash(a,b)
        events[2].record()
        gx,gy=torch.autograd.grad(z.sum(),(a,b))
    else:
        D=sd.pairwise_sq_euclidean(a,b)
        events[1].record()
        z=sd.soft_dtw_from_dist(D,backend={'v1':'global','v2':'shared','v4':'tiled'}[method])
        events[2].record()
        gd,=torch.autograd.grad(z.sum(),(D,))
        events[3].record()
        gx,gy=torch.autograd.grad(D,(a,b),gd)
    events[4].record()
    events[4].synchronize()
    peak=(torch.cuda.max_memory_allocated()-baseline)/1048576
    def dt(i,j):return events[i].elapsed_time(events[j])
    fused=method.startswith('v5')
    return [dt(0,4),dt(0,2),dt(2,4),peak,*(['']*4 if fused else [dt(0,1),dt(1,2),dt(2,3),dt(3,4)])]

if __name__=='__main__':
    torch.manual_seed(20261219)
    torch.backends.cuda.matmul.allow_tf32=False
    print(sys.version, torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0))
    print('FP32 TF32 disabled, gamma=1, same tensors across methods, 3 blocks x 7 measurements, 2 warmups/block')
    base=sd._get_cuda_ext()
    control=cache_variant()
    out=ROOT/'results'/'ablation'
    out.mkdir(parents=True,exist_ok=True)
    for m,n,c in [(33,35,19),(41,29,3),(64,64,16)]:
        compare(torch.randn(2,m,c,device='cuda',dtype=torch.float64),torch.randn(2,n,c,device='cuda',dtype=torch.float64))
    events=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
    for e in events:e.record()
    rng=random.Random(20261219)
    with (out/'timings.csv').open('w',newline='') as stream,(out/'equivalence.csv').open('w',newline='') as chk:
        csvout=csv.writer(stream)
        eq=csv.writer(chk)
        eq.writerow(['B','L','C','out_max_abs','gx_max_abs','gy_max_abs'])
        csvout.writerow(['B','L','C','method','block','iteration','total_ms','forward_ms','backward_ms','peak_MiB','dist_ms','dp_f_ms','dp_b_ms','xy_ms'])
        cases=[(512,16),(1024,16),(2048,16),(128,16),(256,16),(1024,1),(1024,4),(1024,8),(1024,17),(1024,32),(1024,64)]
        for L,C in cases:
            B=64
            x,y=[torch.randn(B,L,C,device='cuda') for _ in range(2)]
            eq.writerow([B,L,C,*compare(x,y)])
            chk.flush()
            methods=['v4','v5','v5cache']
            if C==16:methods=['v1','v2']+methods
            stats={k:[] for k in methods}
            for block in range(3):
                rng.shuffle(methods)
                for k in methods:
                    for i in range(-2,7):
                        vals=timed(k,x,y,events)
                        if i>=0:
                            csvout.writerow([B,L,C,k,block,i,*vals])
                            stats[k].append(vals)
                    stream.flush()
            for k,values in stats.items():
                print(L,C,k,'medians:',*[round(stat.median(v),5) if v[0]!='' else '-' for v in zip(*values)])
    print('ABLATION COMPLETE')
