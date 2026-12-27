"""2x2 ablation. Vary the exponent argument and the final softmin reconstruction separately."""
from pathlib import Path
from torch.utils.cpp_extension import load
s=Path('build/kernels.cu').read_text()
src=s[:s.index('template <typename scalar_t, bool SAVE_R>')]
orig=s[len(src):s.index('template <typename scalar_t, bool SAVE_R>',len(src)+1)]
bind=[]
for mode in ['shift_only','restore_only']:
    f=orig.replace('forward_v5N','forward_'+mode)
    expr="""const float u=fminf(r_diag,fminf(r_up,r_left));
                    const float x0=-r_diag*inv_gamma, x1=-r_up*inv_gamma, x2=-r_left*inv_gamma;
                    const float m0=x0>x1 ? x0:x1; const float ma=m0>x2 ? m0:x2;
                    """
    if mode=='shift_only':
        expr+="""const float z=expf((u-r_diag)*inv_gamma)+expf((u-r_up)*inv_gamma)+expf((u-r_left)*inv_gamma);
                    const float r_val=d_ij+(-gamma*(ma+logf(z)));"""
    else:
        expr+="""const float z=expf(x0-ma)+expf(x1-ma)+expf(x2-ma);
                    const float r_val=d_ij+(u-gamma*logf(z));"""
    f=f.replace('const scalar_t r_val = d_ij + softmin3(r_diag, r_up, r_left, inv_gamma, gamma);',expr)
    assert 'const float z=' in f
    src+=f
    bind.append(f'm.def("f_{mode}", &forward_{mode});')
src+='\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m){\n'+'\n'.join(bind)+'\n}\n'
Path('cross').mkdir(exist_ok=True)
Path('cross/cross.cu').write_text(src,encoding='utf8')
print(load(name='cross_sdtw',sources=['cross/cross.cu'],build_directory='cross',extra_cflags=['-O3'],extra_cuda_cflags=['-O3','-std=c++17'],verbose=True))
