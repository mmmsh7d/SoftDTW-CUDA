import torch
torch.backends.cuda.matmul.allow_tf32=False
seeds=range(20261224,20261229)
gammas=[1.,0.1,0.01,2.,0.001]
def inputs(seed,L=2048,b=64):
    torch.manual_seed(seed)
    def rand(*s):return torch.randn(*s,device='cuda',dtype=torch.float32)
    rand(4,35,16); rand(4,41,16)
    return rand(b,L,16),rand(b,L,16)
if __name__=='__main__':
    from reference import reference
    import time,os,sys
    os.makedirs('refs',exist_ok=True)
    print(torch.__version__,torch.cuda.get_device_name(0))
    for s in seeds:
        x,y=inputs(s)
        for g in gammas:
            p=f'refs/{s}_{g}.pt'
            if os.path.exists(p):continue
            t=time.time()
            z,gx,gy=reference(x,y,g)
            assert all(torch.isfinite(a).all() for a in (z,gx,gy))
            torch.save((z.cpu(),gx.cpu(),gy.cpu()),p+'.tmp')
            os.replace(p+'.tmp',p)
            print(s,g,time.time()-t)
