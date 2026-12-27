"""Generate experimental kernels from the included unmodified Soft-DTW source."""
from pathlib import Path
from torch.utils.cpp_extension import load
s=Path('soft_dtw_kernels.cu').read_text(encoding='utf8')
def cut(a,b):
    i=s.index(a)
    return s[i:s.index(b,i)]
src=cut('#include','// v1:')+cut('template <typename KernelT>\nvoid configure_dynamic_smem','// C++ / PyTorch Dispatch')+cut('int choose_tiled_warps','std::vector<torch::Tensor> soft_dtw_forward_tiled')
fwd=cut('template <typename scalar_t, bool SAVE_R>\n__global__ void soft_dtw_forward_flash_kernel','template <typename scalar_t, bool LocalNorm>')
bwd=cut('template <typename scalar_t, bool LocalNorm>','int choose_threads(')
fw=cut('std::vector<torch::Tensor> soft_dtw_forward_flash(','template <bool LocalNorm>')
bw=cut('template <bool LocalNorm>\nstd::vector<torch::Tensor> soft_dtw_backward_flash','PYBIND11_MODULE')
# FP32 inputs, squared distances, normalized backward and gradient accumulation in every mode.
# C uses double for DP state, including the predecessor subtraction, before float exponentials.
bindings=[]
for mode in ['v5N','A','B','C','Nat']:
    f=fwd
    w=fw.replace('AT_DISPATCH_FLOATING_TYPES(X.scalar_type(), "soft_dtw_forward_flash", [&] {','{ using scalar_t=float; TORCH_CHECK(X.scalar_type()==at::kFloat && Y.scalar_type()==at::kFloat);').replace('    });','    }')
    if mode=='C':
        f=f.replace('const scalar_t* __restrict__ X','const float* __restrict__ X').replace('const scalar_t* __restrict__ Y','const float* __restrict__ Y')
        for t in ['Xb','Yb']: f=f.replace('const scalar_t* '+t,'const float* '+t)
        f=f.replace('scalar_t x_reg','float x_reg').replace('scalar_t acc =','float acc =').replace('const scalar_t diff = x_reg[k] - sub[c * 17 + k];','const float diff = x_reg[k] - float(sub[c * 17 + k]);')
        w=w.replace('using scalar_t=float','using scalar_t=double').replace('X.options()','X.options().dtype(at::kDouble)').replace('X.data_ptr<scalar_t>','X.data_ptr<float>').replace('Y.data_ptr<scalar_t>','Y.data_ptr<float>')
    if mode in ['A','B','Nat']:
        expr='const float m=fminf(r_diag,fminf(r_up,r_left));\n                    '
        if mode=='A':
            expr+='const float z=expf((m-r_diag)*inv_gamma)+expf((m-r_up)*inv_gamma)+expf((m-r_left)*inv_gamma);\n                    const float r_val=d_ij+(m-gamma*logf(z));'
        else:
            fn='2' if mode=='B' else ''
            expr+=f'const float z=exp{fn}f(m-r_diag)+exp{fn}f(m-r_up)+exp{fn}f(m-r_left);\n                    const float r_val=__fmul_rn(d_ij,inv_gamma)+(m-log{fn}f(z));'
            f=f.replace('out[b] = r_val;', 'out[b] = r_val * gamma;')
            if mode=='B':
                w=w.replace('static_cast<scalar_t>(gamma);','static_cast<scalar_t>(gamma*0.6931471805599453);').replace('1.0 / gamma','1.4426950408889634 / gamma')
        f=f.replace('const scalar_t r_val = d_ij + softmin3(r_diag, r_up, r_left, inv_gamma, gamma);',expr)
    src+='\n'+(f+w).replace('soft_dtw_forward_flash','forward_'+mode)
    bindings.append(f'm.def("f_{mode}", &forward_{mode});')
for mode in ['float','double']:
    b=bwd
    w=bw.replace('AT_DISPATCH_FLOATING_TYPES(X.scalar_type(), "soft_dtw_backward_flash", [&] {','{ using scalar_t=float;').replace('    });','    }')
    if mode=='double':
        b=b.replace('const scalar_t* __restrict__ R,','const double* __restrict__ R,').replace('const scalar_t* Rb =','const double* Rb =').replace('warp_id * 2112','warp_id * 3072').replace('scalar_t* R_tile = bufB;', 'double* R_tile = reinterpret_cast<double*>(bufB);')
        for v in ['up','left','diag','q_val','inf']:
            b=b.replace('const scalar_t '+v+' =','const double '+v+' =').replace('const scalar_t '+v+'=','const double '+v+'=')
        for v in ['up','left','diag']:
            b=b.replace('(q_val-'+v+')*inv_gamma','float(q_val-'+v+')*inv_gamma')
        w=w.replace('R.data_ptr<scalar_t>()','R.data_ptr<double>()').replace('2112','3072')
    src+='\n'+(b+w).replace('soft_dtw_backward_flash','backward_'+mode)
    bindings.append(f'm.def("b_{mode}", &backward_{mode}<true>);')
src+='\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m){\n'+'\n'.join(bindings)+'\n}\n'
Path('build').mkdir(exist_ok=True)
Path('build/kernels.cu').write_text(src,encoding='utf8')
ext=load(name='gamma_sdtw',sources=['build/kernels.cu'],build_directory='build',extra_cflags=['-O3'],extra_cuda_cflags=['-O3','-std=c++17'],verbose=True)
print(ext)
