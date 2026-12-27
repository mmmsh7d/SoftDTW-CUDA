"""
Mainstream open-source CUDA baseline adapter for head-to-head comparison:
  1. Uses `pysdtw` (https://github.com/toinsson/pysdtw, PyPI package built on Numba CUDA)
     if installed.
  2. Otherwise, if `numba` is installed, runs the canonical Maghoumi
     `pytorch-softdtw-cuda` (https://github.com/Maghoumi/pytorch-softdtw-cuda)
     Numba-CUDA anti-diagonal kernel (noting its architectural L <= 1024 thread-block cap).
  3. Gracefully reports unavailable if neither `pysdtw` nor `numba` is installed.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch.autograd import Function

_HAS_PYSDTW = False
_HAS_NUMBA = False

try:
    import pysdtw  # type: ignore
    _HAS_PYSDTW = True
except ImportError:
    pass

try:
    from numba import cuda as numba_cuda  # type: ignore
    _HAS_NUMBA = True
except ImportError:
    numba_cuda = None


if _HAS_NUMBA:
    @numba_cuda.jit
    def _maghoumi_fwd_numba_kernel(D, gamma, inv_gamma, M, N, n_passes, R):
        b = numba_cuda.blockIdx.x
        tid = numba_cuda.threadIdx.x
        I = tid
        for p in range(n_passes):
            J = max(0, min(p - I, N - 1))
            i = I + 1
            j = J + 1
            if I + J == p and (I < M and J < N):
                r0 = -R[b, i - 1, j - 1] * inv_gamma
                r1 = -R[b, i - 1, j] * inv_gamma
                r2 = -R[b, i, j - 1] * inv_gamma
                rmax = max(max(r0, r1), r2)
                rsum = math.exp(r0 - rmax) + math.exp(r1 - rmax) + math.exp(r2 - rmax)
                softmin = -gamma * (math.log(rsum) + rmax)
                R[b, i, j] = D[b, i - 1, j - 1] + softmin
            numba_cuda.syncthreads()

    @numba_cuda.jit
    def _maghoumi_bwd_numba_kernel(D, R, inv_gamma, M, N, n_passes, E):
        b = numba_cuda.blockIdx.x
        tid = numba_cuda.threadIdx.x
        I = tid
        for p in range(n_passes):
            rev_p = n_passes - p - 1
            J = max(0, min(rev_p - I, N - 1))
            i = I + 1
            j = J + 1
            if I + J == rev_p and (I < M and J < N):
                if math.isinf(R[b, i, j]):
                    R[b, i, j] = -math.inf
                a = math.exp((R[b, i + 1, j] - R[b, i, j] - D[b, i + 1, j]) * inv_gamma)
                b_w = math.exp((R[b, i, j + 1] - R[b, i, j] - D[b, i, j + 1]) * inv_gamma)
                c = math.exp((R[b, i + 1, j + 1] - R[b, i, j] - D[b, i + 1, j + 1]) * inv_gamma)
                E[b, i, j] = E[b, i + 1, j] * a + E[b, i, j + 1] * b_w + E[b, i + 1, j + 1] * c
            numba_cuda.syncthreads()

    class _MaghoumiNumbaFunction(Function):
        """Canonical Maghoumi `pytorch-softdtw-cuda` Numba CUDA implementation (capped at L <= 1024)."""

        @staticmethod
        def forward(ctx, D: torch.Tensor, gamma: float):
            B, M, N = D.shape
            threads = max(M, N)
            if threads > 1024:
                raise RuntimeError("Maghoumi pytorch-softdtw-cuda hard limit: max(M, N) > 1024 exceeds CUDA block size")
            dtype = D.dtype
            dev = D.device
            R = torch.full((B, M + 2, N + 2), float("inf"), dtype=dtype, device=dev)
            R[:, 0, 0] = 0.0
            _maghoumi_fwd_numba_kernel[B, threads](
                numba_cuda.as_cuda_array(D.detach()),
                float(gamma),
                float(1.0 / gamma),
                M, N, M + N - 1,
                numba_cuda.as_cuda_array(R),
            )
            ctx.save_for_backward(D, R.clone())
            ctx.gamma = float(gamma)
            return R[:, M, N]

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            D, R = ctx.saved_tensors
            B, M, N = D.shape
            threads = max(M, N)
            dtype = D.dtype
            dev = D.device
            D_pad = torch.zeros((B, M + 2, N + 2), dtype=dtype, device=dev)
            D_pad[:, 1:M + 1, 1:N + 1] = D
            E = torch.zeros((B, M + 2, N + 2), dtype=dtype, device=dev)
            E[:, M + 1, N + 1] = 1.0
            R[:, :, -1] = -float("inf")
            R[:, -1, :] = -float("inf")
            R[:, M + 1, N + 1] = R[:, M, N]
            _maghoumi_bwd_numba_kernel[B, threads](
                numba_cuda.as_cuda_array(D_pad),
                numba_cuda.as_cuda_array(R),
                float(1.0 / ctx.gamma),
                M, N, M + N - 1,
                numba_cuda.as_cuda_array(E),
            )
            G = E[:, 1:M + 1, 1:N + 1]
            return grad_output.view(-1, 1, 1) * G, None


def get_open_source_backend_name() -> Optional[str]:
    if _HAS_PYSDTW:
        return "pysdtw (Numba CUDA)"
    if _HAS_NUMBA:
        return "Maghoumi Numba-CUDA"
    return None


def run_open_source_softdtw(x: torch.Tensor, y: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """Run mainstream open-source Numba-CUDA Soft-DTW (`pysdtw` or `Maghoumi`)."""
    if _HAS_PYSDTW:
        sdtw = pysdtw.SoftDTW(use_cuda=True, gamma=gamma)
        return sdtw(x, y)
    if _HAS_NUMBA:
        x_norm = (x * x).sum(dim=-1, keepdim=True)
        y_norm = (y * y).sum(dim=-1, keepdim=True).transpose(1, 2)
        D = (x_norm + y_norm - 2.0 * torch.bmm(x, y.transpose(1, 2))).clamp_min(0.0)
        return _MaghoumiNumbaFunction.apply(D, gamma)
    raise RuntimeError("Neither `pysdtw` nor `numba` is installed (`pip install pysdtw numba`).")
