from bench import *
sys.path.insert(0,str(Path('cross').resolve()))
import cross_sdtw as cross
f,w=writer('crosscheck','seed gamma method rel_f max_f rel_x max_x rel_y max_y')
for seed in seeds:
    x,y=inputs(seed)
    for g in gammas:
        ref=torch.load(f'refs/{seed}_{g}.pt',map_location='cuda',weights_only=True)
        for k in ['shift_only','restore_only']:
            z,r=getattr(cross,'f_'+k)(x,y,g,True)
            gx,gy=ext.b_float(x,y,r,torch.ones_like(z),g,True,True)
            e=errors((z,gx,gy),ref)
            w.writerow([seed,g,k,*e])
            print(seed,g,k,*e[::2])
            del r
f.close()
