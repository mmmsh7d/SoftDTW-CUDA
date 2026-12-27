"""Isolate the rounding at the DP state storage boundary; no timing here."""
from bench import *
f,w=writer('diagnostics','seed gamma method rel_x vs_C')
for seed in seeds:
    x,y=inputs(seed)
    for g in gammas:
        ref=torch.load(f'refs/{seed}_{g}.pt',map_location='cuda',weights_only=True)[1]
        z,r=ext.f_C(x,y,g,True)
        go=torch.ones_like(z,dtype=torch.float32)
        def back(a):
            op=ext.b_double if a.dtype==torch.float64 else ext.b_float
            return op(x,y,a,go,g,True,True)[0].double()
        precise=back(r)
        def record(label,a):
            b=back(a)
            w.writerow([seed,g,label,((b-ref).norm()/ref.norm()).item(),((b-precise).norm()/precise.norm()).item()])
        record('C_round_once',r.float())
        del r
        for k in ['v5N','A']:
            record(k,getattr(ext,'f_'+k)(x,y,g,True)[1])
        # Natural uniform scaling uses the same backward as v5N with inverse temperature 1.
        # For g=1 or g=2 the two forward transition rules are identical in normal range.
        if g in [1.,2.]:
            a=ext.f_v5N(x,y,g,True)[1]
            b=ext.f_Nat(x,y,g,True)[1]
            print('power-of-two scale',seed,g,torch.equal(a,b*g))
            del a,b
        print(seed,g)
f.close()
