import torch
@torch.no_grad()
def reference(x,y,gamma=1.):
    B,L,_=x.shape;assert x.shape==y.shape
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
        R[:,i,j]=D[:,i-1,j-1]-gamma*torch.logsumexp(-a/gamma,dim=2)
    E[:,L,L]=1
    for k in range(2*L,1,-1):
        i,j,a=diag(k)
        g=E[:,i,j,None]*torch.softmax(-a/gamma,dim=2)
        E[:,i-1,j]+=g[:,:,0]
        E[:,i,j-1]+=g[:,:,1]
        E[:,i-1,j-1]+=g[:,:,2]
    A=E[:,1:,1:]
    gx=2*(A.sum(2,True)*x-torch.bmm(A,y))
    gy=2*(A.sum(1)[:,:,None]*y-torch.bmm(A.mT,x))
    return R[:,L,L].clone(),gx,gy
