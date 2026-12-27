"""Generate extra backward entry points without changing the original CUDA paths."""
from pathlib import Path
root=Path(__file__).resolve().parent
src=(root/'csrc/soft_dtw_kernels.cu').read_text('utf8')
parent=r'''
                    // R is immutable. At tile boundaries load the one-cell halo from R.
                    const scalar_t inf = pos_inf<scalar_t>();
                    const size_t ix = static_cast<size_t>(gi)*N + gj;
                    const scalar_t up = lane ? R_tile[(lane-1)*32+c] : (gi ? Rb[ix-N] : inf);
                    const scalar_t left = c ? R_tile[lane*32+c-1] : (gj ? Rb[ix-1] : inf);
                    const scalar_t diag = (lane && c) ? R_tile[(lane-1)*32+c-1] :
                         ((gi && gj) ? Rb[ix-N-1] : ((!gi && !gj) ? scalar_t(0) : inf));
'''
weights=r'''
                    const scalar_t wu = fast_exp(min(scalar_t(0),(q_val-up)*inv_gamma));
                    const scalar_t wl = fast_exp(min(scalar_t(0),(q_val-left)*inv_gamma));
                    const scalar_t wd = fast_exp(min(scalar_t(0),(q_val-diag)*inv_gamma));
                    const scalar_t scaled = e_val / ((wu + wl) + wd);
'''
push=r'''
            // Send the three already weighted messages, rather than repeating exponentials.
            // E carries horizontal/vertical messages, Q carries diagonal ones.
            scalar_t to_left = (tj+1<TN && lane<tile_h) ? E_left_buf[ti*32+lane] : scalar_t(0);
            scalar_t to_diag = (tj+1<TN && lane<tile_h) ? Q_left_buf[ti*32+lane] : scalar_t(0);
            scalar_t to_up = 0;
            scalar_t diag_next = __shfl_down_sync(0xffffffffu,to_diag,1);
            if (lane+1==tile_h && ti+1<TM && tj+1<TN)
                diag_next=E_cor_next2[ti+1];
            __syncwarp();
            for(int p=tile_h+tile_w-2;p>=0;--p) {
                scalar_t from_down=__shfl_down_sync(0xffffffffu,to_up,1);
                scalar_t next_diag=__shfl_down_sync(0xffffffffu,to_diag,1);
                const int c=p-lane;
                if(lane<tile_h && c>=0 && c<tile_w) {
                    const int gi=r0+lane, gj=c0+c;
                    if (lane+1==tile_h) {
                        from_down=ti+1<TM ? E_top_next1[(ti+1)*32+c] : scalar_t(0);
                        next_diag=ti+1<TM ? Q_top_next1[(ti+1)*32+c] : scalar_t(0);
                    }
                    const scalar_t e_val=(gi==M-1 && gj==N-1) ? scalar_t(1) :
                        ((from_down + to_left) + diag_next);
                    D_tile[lane*32+c]=g_out*e_val;
                    diag_next=next_diag;
''' + parent + '''
                    const scalar_t q_val=min(up,min(left,diag));
''' + weights + '''
                    to_up=wu*scaled;
                    to_left=wl*scaled;
                    to_diag=wd*scaled;
                    if (!lane && ti>0) {
                        E_top_curr[ti*32+c]=to_up;
                        Q_top_curr[ti*32+c]=to_diag;
                        if (!c && tj>0) E_cor_curr[ti]=to_diag;
                    }
                }
            }
            if(tj>0 && lane<tile_h) {
                E_left_buf[ti*32+lane]=to_left;
                Q_left_buf[ti*32+lane]=to_diag;
            }
'''
def block(s,begin):
    i=s.index(begin)
    return s[i:s.index('\n}',i)+2]
ks=[];hosts=[];defs=[]
for suffix in ('tiled','flash'):
    name='soft_dtw_backward_'+suffix
    kernel=block(src,'template <typename scalar_t>\n__global__ void '+name+'_kernel(')
    host=block(src,('torch::Tensor ' if suffix=='tiled' else 'std::vector<torch::Tensor> ')+name+'(')
    for mode in ('renorm','local','push'):
        k=kernel
        if mode!='renorm':
            if suffix=='flash':
                k=k[:k.index('            // 1. Recompute D_tile')]+k[k.index('            // 2. Coalesced row-wise load of R_tile'):]
            else:
                k=k.replace('D_tile[r * 32 + lane] = Db[gidx];','// D not used in normalized backward.')
            k=k.replace('const scalar_t d_cur = D_tile[lane * 32 + c];','')
        if mode=='push':
            before=k.index('            const scalar_t e_right_in')
            after=k.index('            __syncwarp();',k.index('Q_left_buf[ti * 32 + lane] = q_curr;'))
            k=k[:before]+push+k[after:]
        else:
            pivot='r_cur - d_cur' if mode=='renorm' else 'min(up,min(left,diag))'
            i=k.index('                    const scalar_t q_val = r_cur - d_cur;')
            j=k.index('\n',k.index('D_tile[lane * 32 + c] = g_out * e_val;',i))
            # Store the true adjoint at this cell. Only outgoing weights get rescaled.
            k=k[:i]+'''                    D_tile[lane * 32 + c] = g_out * e_val;
'''+parent+'                    const scalar_t q_val = '+pivot+';\n'+weights+'''
                    e_val = scaled;'''+k[j:]
        assert k!=kernel
        if mode!='renorm':assert 'r_cur - d_cur' not in k
        new=name+'_'+mode
        ks.append(k.replace(name,new))
        hosts.append(host.replace(name,new))
        defs.append('    m.def("backward_'+suffix+'_'+mode+'", &'+new+');')
src=src.replace('}  // namespace','\n\n'.join(ks)+'\n}  // namespace')
src=src.replace('PYBIND11_MODULE(', '\n\n'.join(hosts)+'\n\nPYBIND11_MODULE(')
src=src.rstrip()[:-1]+'\n'.join(defs)+'\n}\n'
(root/'csrc/variants.cu').write_text(src,encoding='utf8')
