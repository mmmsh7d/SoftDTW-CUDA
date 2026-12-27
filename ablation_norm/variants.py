"""Use independent autograd classes for each mode, sharing one compiled extension."""
import importlib.util
from functools import lru_cache
from pathlib import Path
from torch.utils.cpp_extension import load
ROOT=Path(__file__).resolve().parent
@lru_cache(None)
def extension():
    path=ROOT/'build'
    path.mkdir(exist_ok=True)
    return load(name='local_norm_ablation',sources=[str(ROOT/'csrc/variants.cu')],
        build_directory=str(path),extra_cflags=['-O3'],extra_cuda_cflags=['-O3','-std=c++17'],verbose=False)
class Binding:
    def __init__(self,mode):
        ext=extension()
        self.forward_tiled=ext.forward_tiled
        self.forward_flash=ext.forward_flash
        suffix='' if mode=='base' else '_'+mode
        self.backward_tiled=getattr(ext,'backward_tiled'+suffix)
        self.backward_flash=getattr(ext,'backward_flash'+suffix)
@lru_cache(None)
def module(mode):
    assert mode in ('base','renorm','local','push')
    spec=importlib.util.spec_from_file_location('sdtw_'+mode,ROOT/'soft_dtw.py')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._EXT_CACHE=Binding(mode)
    return mod
def operator(v,mode='push',gamma=1.0):
    return module(mode).SoftDTWLoss(gamma=gamma,backend={'v4':'tiled','v5':'flash'}[v],reduction='none')
if __name__=='__main__':
    print(extension())
