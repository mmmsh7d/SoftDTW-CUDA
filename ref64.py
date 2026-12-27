"""Independent FP64 softmin DP and local adjoint on the 64 pairs at L=2048."""
import sys,csv,os
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
if os.environ.get('NUMBA_TOOLKIT'):
    old=os.environ['CUDA_HOME']
    os.environ['CUDA_HOME']=os.environ['NUMBA_TOOLKIT']
    from numba.cuda.cuda_paths import get_cuda_paths
    get_cuda_paths()
    os.environ['CUDA_HOME']=old
import torch,torchdtw,flash_softdtw,importlib
from soft_dtw import pairwise_sq_euclidean as dist,SoftDTWLoss
torch.manual_seed(20261224)
torch.backends.cuda.matmul.allow_tf32=False
def sample(*shape):return torch.randn(*shape,device='cuda',dtype=torch.float32)
sample(4,35,16);sample(4,41,16)
B,L=64,2048
x,y=sample(B,L,16),sample(B,L,16)
@torch.no_grad()
def reference(x,y):
    x=x.double();y=y.double()
    D=x.square().sum(-1,True)+y.square().sum(-1)[:,None,:]-2*torch.bmm(x,y.mT)
    R=torch.full((B,L+1,L+1),float('inf'),device='cuda',dtype=torch.double)
    R[:,0,0]=0
    E=torch.zeros_like(R)
    idx=torch.arange(L+1,device='cuda')
    def diag(k):
        i=idx[max(1,k-L):min(L,k-1)+1];j=k-i
        return i,j,torch.stack((R[:,i-1,j],R[:,i,j-1],R[:,i-1,j-1]),dim=2)
    for k in range(2,2*L+1):
        i,j,a=diag(k)
        R[:,i,j]=D[:,i-1,j-1]-torch.logsumexp(-a,dim=2)
    E[:,L,L]=1
    for k in range(2*L,1,-1):
        i,j,a=diag(k)
        g=E[:,i,j,None]*torch.softmax(-a,dim=2)
        E[:,i-1,j]+=g[:,:,0]
        E[:,i,j-1]+=g[:,:,1]
        E[:,i-1,j-1]+=g[:,:,2]
    A=E[:,1:,1:]
    gx=2*(A.sum(2,True)*x-torch.bmm(A,y))
    gy=2*(A.sum(1)[:,:,None]*y-torch.bmm(A.mT,x))
    return R[:,L,L].clone(),gx,gy
ref=reference(x,y)
print('FP64 reference',ref[0][:3],ref[1].norm())
methods={'v1-fp64':SoftDTWLoss(backend='global',reduction='none')}
methods.update({f'v{i}':SoftDTWLoss(backend=k,reduction='none') for i,k in enumerate(['global','shared','fused','tiled','flash'],1)})
methods.update({'torchdtw':lambda x,y:torchdtw.soft_dtw(dist(x,y),gamma=1.),'Flash':lambda x,y:flash_softdtw.soft_dtw(dist(x,y),gamma=1.)})
if '--bgu' in sys.argv:
    for name in ('softdtw_cuda','sdtw_cuda_torch','softdtw_cuda_torch','sdtw'):
        try:m=importlib.import_module(name)
        except ImportError:continue
        cls=getattr(m,'SoftDTW',None) or getattr(m,'SoftDTWCuda',None)
        if cls:
            methods.update({'BGU-U':cls(gamma=1.,fused=False),'BGU-F':cls(gamma=1.,fused=True)})
            break
out=Path('results/dec24');out.mkdir(exist_ok=True,parents=True)
with open(out/'fp64.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow('method,max_f,rel_f,max_x,rel_x,max_y,rel_y'.split(','))
    for key,fn in methods.items():
        items=[]
        for a,b in zip(x.split(4),y.split(4)) if key=='v1-fp64' else [(x,y)]:
            if key=='v1-fp64':a,b=a.double(),b.double()
            a,b=[q.detach().requires_grad_(key!='v3') for q in (a,b)]
            z=fn(a,b).reshape(-1)
            items.append((z.detach(),*torch.autograd.grad(z.sum(),(a,b))) if key!='v3' else (z,))
        errs=[]
        for u,v in zip(zip(*items),ref):
            diff=torch.cat(u).double()-v
            errs.extend([diff.abs().max().item(),(diff.norm()/v.norm()).item()])
        w.writerow([key,*errs]);f.flush();print(key,*errs)
