"""Small-gamma diagnostic. Same D and CUDA R for two alternative CPU backward algorithms."""
from pathlib import Path
import sys, csv
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import soft_dtw as sd

@torch.no_grad()
def log_backward(D,R,g,normalized,linear=False):
    # Push log E from each child to three parents. Invalid cells remain -inf.
    B,M,N=D.shape
    r=torch.full((B,M+1,N+1),float('inf'))
    r[:,0,0]=0
    r[:,1:,1:]=R
    e=torch.full_like(r,-float('inf'))
    e[:,M,N]=0
    if linear:
        e.zero_()
        e[:,M,N]=1
    for diag in range(M+N,1,-1):
        i=torch.arange(max(1,diag-N),min(diag,M+1))
        j=diag-i
        parents=[(i-1,j-1),(i-1,j),(i,j-1)]
        pred=torch.stack([r[:,u,v] for u,v in parents],dim=-1)
        if normalized:
            # local derivative with shifted logits, without subtracting D from rounded R
            w=torch.log_softmax((pred.amin(-1,keepdim=True)-pred)/g,dim=-1)
        else:
            q=R[:,i-1,j-1]-D[:,i-1,j-1]
            w=((q.unsqueeze(-1)-pred)*(1.0/g)).clamp_max(0.)
        for t,(u,v) in enumerate(parents):
            if linear:
                e[:,u,v]+=e[:,i,j]*w[:,:,t].exp()
            else:
                e[:,u,v]=torch.logaddexp(e[:,u,v],e[:,i,j]+w[:,:,t])
    return e[:,1:,1:] if linear else e[:,1:,1:].exp()

def rel(a,b):
    return ((a.double()-b).flatten(1).norm(dim=1)/b.flatten(1).norm(dim=1).clamp_min(1e-30))

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.manual_seed(20261219)
    B,L,C=8,64,4
    x,y=[torch.randn(B,L,C) for _ in range(2)]
    d=(x[:,:,None,:]-y[:,None,:,:]).square().sum(-1)
    lib=sd._get_cuda_ext()
    target=ROOT/'results/ablation'
    target.mkdir(exist_ok=True,parents=True)
    with (target/'stability.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['gamma','pair','v4_rel_E','logQ_rel_E','logNorm_rel_E','v5_rel_X','v5_rel_Y','linQ_rel_E','linNorm_rel_E','v4_E11','logNorm_E11'])
        for g in (1.,.1,.01,.001,.0001):
            ref=d.double().requires_grad_()
            grad,=torch.autograd.grad(sd.soft_dtw_from_dist_pytorch(ref,g).sum(),(ref,))
            dc=d.cuda()
            out,r=lib.forward_tiled(dc,g,True)
            cuda=lib.backward_tiled(dc,r,torch.ones_like(out),g).cpu()
            logq=log_backward(d,r.cpu(),g,False)
            norm=log_backward(d,r.cpu(),g,True)
            linQ=log_backward(d,r.cpu(),g,False,True)
            linNorm=log_backward(d,r.cpu(),g,True,True)
            xd,yd=x.double().requires_grad_(),y.double().requires_grad_()
            xr,yr=torch.autograd.grad(sd.SoftDTWLoss(gamma=g,backend='pytorch',reduction='sum')(xd,yd),(xd,yd))
            xg,yg=x.cuda().requires_grad_(),y.cuda().requires_grad_()
            gx,gy=torch.autograd.grad(sd.soft_dtw_flash(xg,yg,g).sum(),(xg,yg))
            metrics=[rel(cuda,grad),rel(logq,grad),rel(norm,grad),rel(gx.cpu(),xr),rel(gy.cpu(),yr)]
            metrics += [rel(linQ,grad),rel(linNorm,grad)]
            assert all(torch.isfinite(m).all() for m in metrics)
            for k in range(B):
                writer.writerow([g,k,*[m[k].item() for m in metrics],cuda[k,0,0].item(),norm[k,0,0].item()])
            print(g,'medians',*[float(m.quantile(.5)) for m in metrics],'max',*[float(m.max()) for m in metrics])
    print('STABILITY COMPLETE')
