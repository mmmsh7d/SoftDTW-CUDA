import torch,csv
from variants import operator, module
from soft_dtw import pairwise_sq_euclidean as dist,soft_dtw_from_dist_pytorch
torch.manual_seed(21)
torch.backends.cuda.matmul.allow_tf32=False
def evaluate(fn,x,y,seed):
    value=fn(x,y)
    return (value.detach(),*torch.autograd.grad(value,(x,y),seed))
with open("validation.csv","w",newline="") as f:
    w=csv.writer(f);w.writerow('M N C gamma method mode max_out max_dx max_dy'.split())
    for M,N,C,g in [(1,1,1,1.),(1,35,3,.5),(38,1,1,1.),(31,32,16,2.),(32,32,4,1.),(33,35,19,.5),(65,34,3,1.),(65,66,17,.03)]:
        x,y=[torch.randn(2,L,C,dtype=torch.double,device='cuda',requires_grad=True) for L in (M,N)]
        seed=x.new_tensor([.35,-1.1])
        ref=evaluate(lambda a,b:soft_dtw_from_dist_pytorch(dist(a,b),g),x,y,seed)
        for v in ('v4','v5'):
            for mode in ('base','renorm','local','push'):
                op=operator(v,mode,g)
                res=evaluate(op,x,y,seed)
                err=[(t-u).abs().max().item() for t,u in zip(res,ref)]
                w.writerow([M,N,C,g,v,mode,*err]);f.flush()
                assert max(err)<1e-7,(M,N,v,mode,err)
                if M==33:
                    assert torch.autograd.gradcheck(op,(x,y),fast_mode=True,eps=1.e-6,atol=1.e-4,rtol=1.e-3)
                    print('gradcheck passed',v,mode)
        print("verified",M,N,C,g)
print('OK')
