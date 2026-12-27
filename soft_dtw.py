"""
PyTorch interface for multi-level CUDA Soft-DTW operators.

Versions:
  - v0 ('pytorch'): Pure PyTorch anti-diagonal/DP baseline (reference & exact autograd)
  - v1 ('global'):  CUDA global-memory anti-diagonal wavefront (forward + backward)
  - v2 ('shared'):  CUDA shared-memory 3-diagonal rolling wavefront
                    (forward eliminates R global reads; backward rolls E & Q=R-D to cut
                    global accesses from 11 -> 3 per cell and eliminate global E buffer)
  - v3 ('fused'):   IO-aware fused pairwise squared-L2 + rolling shared-memory forward
                    (no B*M*N distance matrix D or DP table R materialized in HBM)
  - v4 ('tiled'):   32x32 warp-tiled coalesced HBM access + register warp-shuffle
                    (__shfl_up_sync / __shfl_down_sync), fixing stride-(N-1) uncoalesced
                    DRAM traffic and cutting __syncthreads() count by ~32x
  - v5_a (default): centered forward softmin + v5_norm backward.
  - v5_norm: v5 with locally normalized predecessor weights in backward.
  - v5_base ('tiled_fused' / alias 'flash'):
                    Tiled-Fused Soft-DTW (32x32 warp-tiled IO-aware fused forward & backward):
                    computes D_tile on-chip without materializing B*M*N distance matrix D
                    or grad_D in HBM (0 MB extra inference memory; ~80% less training memory vs v1;
                    race-free direct grad_X & grad_Y accumulation without atomics)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

import torch
import torch.nn as nn
from torch.autograd import Function
from torch.utils.cpp_extension import load

_EXT_CACHE = None


def _get_cuda_ext():
    """JIT-compile and cache the CUDA extension on first use."""
    global _EXT_CACHE
    if _EXT_CACHE is not None:
        return _EXT_CACHE

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Run on a GPU machine (e.g., RTX 3090).")

    root = Path(__file__).resolve().parent
    src_path = root / "csrc" / "soft_dtw_kernels.cu"
    build_dir = root / "build_ext"
    build_dir.mkdir(exist_ok=True)

    _EXT_CACHE = load(
        name="cuda_soft_dtw_ext",
        sources=[str(src_path)],
        build_directory=str(build_dir),
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-std=c++17"],
        verbose=False,
    )
    return _EXT_CACHE


def pairwise_sq_euclidean(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Compute pairwise squared Euclidean distance matrix D[b, i, j] = ||x[b, i] - y[b, j]||^2.
    Uses exact difference formulation in FP64 (for gradcheck), and cuBLAS-backed
    ||x||^2 + ||y||^2 - 2 x y^T in FP32 so unfused v1/v2 baselines are apples-to-apples
    (fair cuBLAS baseline) against v3 fused forward.
    """
    if x.dtype == torch.float64:
        diff = x.unsqueeze(2) - y.unsqueeze(1)  # [B, M, N, C]
        return (diff * diff).sum(dim=-1)
    x_norm = (x * x).sum(dim=-1, keepdim=True)                    # [B, M, 1]
    y_norm = (y * y).sum(dim=-1, keepdim=True).transpose(1, 2)    # [B, 1, N]
    dist = x_norm + y_norm - 2.0 * torch.bmm(x, y.transpose(1, 2))
    return dist.clamp_min(0.0)


# ============================================================================
# v0: Pure PyTorch Baseline (supports CPU & CUDA, exact autograd reference)
# ============================================================================

def _softmin3_torch(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, gamma: float) -> torch.Tensor:
    stacked = torch.stack([-a / gamma, -b / gamma, -c / gamma], dim=-1)
    return -gamma * torch.logsumexp(stacked, dim=-1)


def soft_dtw_from_dist_pytorch(D: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """
    Pure PyTorch Soft-DTW forward over distance matrix D [B, M, N].
    Uses list-backed rows so PyTorch autograd tracks gradients without in-place errors.
    """
    B, M, N = D.shape
    inf = torch.full((B,), float("inf"), dtype=D.dtype, device=D.device)
    zero = torch.zeros((B,), dtype=D.dtype, device=D.device)

    prev_row = [zero] + [inf] * N  # row 0 (1-indexed: R[0, 0] = 0, R[0, 1..N] = inf)
    for i in range(1, M + 1):
        curr_row = [inf]
        for j in range(1, N + 1):
            r_diag = prev_row[j - 1]
            r_up = prev_row[j]
            r_left = curr_row[j - 1]
            r_val = D[:, i - 1, j - 1] + _softmin3_torch(r_diag, r_up, r_left, gamma)
            curr_row.append(r_val)
        prev_row = curr_row
    return prev_row[N]


# ============================================================================
# v1: CUDA Global Memory Wavefront Autograd Function
# ============================================================================

class _SoftDTWGlobalFunction(Function):
    @staticmethod
    def forward(ctx, D: torch.Tensor, gamma: float) -> torch.Tensor:
        ext = _get_cuda_ext()
        D_contig = D.contiguous()
        out, R = ext.forward_global(D_contig, float(gamma))
        ctx.save_for_backward(D_contig, R)
        ctx.gamma = float(gamma)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        ext = _get_cuda_ext()
        D, R = ctx.saved_tensors
        grad_D = ext.backward_global(D, R, grad_out.contiguous(), ctx.gamma)
        return grad_D, None


# ============================================================================
# v2: CUDA Shared Memory Rolling Wavefront Autograd Function
# ============================================================================

class _SoftDTWSharedFunction(Function):
    @staticmethod
    def forward(ctx, D: torch.Tensor, gamma: float) -> torch.Tensor:
        ext = _get_cuda_ext()
        transposed = D.size(1) > D.size(2)
        D_work = D.transpose(1, 2).contiguous() if transposed else D.contiguous()
        need_grad = ctx.needs_input_grad[0]
        out, R = ext.forward_shared(D_work, float(gamma), bool(need_grad))
        if need_grad:
            ctx.save_for_backward(D_work, R)
        ctx.gamma = float(gamma)
        ctx.transposed = transposed
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        ext = _get_cuda_ext()
        D_work, R = ctx.saved_tensors
        grad_D = ext.backward_shared(D_work, R, grad_out.contiguous(), ctx.gamma)
        if ctx.transposed:
            grad_D = grad_D.transpose(1, 2).contiguous()
        return grad_D, None


# ============================================================================
# v4: 32x32 Warp-Tiled Coalesced + Warp-Shuffle Autograd Function
# ============================================================================

class _SoftDTWTiledFunction(Function):
    @staticmethod
    def forward(ctx, D: torch.Tensor, gamma: float) -> torch.Tensor:
        ext = _get_cuda_ext()
        transposed = D.size(1) > D.size(2)
        D_work = D.transpose(1, 2).contiguous() if transposed else D.contiguous()
        need_grad = ctx.needs_input_grad[0]
        out, R = ext.forward_tiled(D_work, float(gamma), bool(need_grad))
        if need_grad:
            ctx.save_for_backward(D_work, R)
        ctx.gamma = float(gamma)
        ctx.transposed = transposed
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        ext = _get_cuda_ext()
        D_work, R = ctx.saved_tensors
        grad_D = ext.backward_tiled(D_work, R, grad_out.contiguous(), ctx.gamma)
        if ctx.transposed:
            grad_D = grad_D.transpose(1, 2).contiguous()
        return grad_D, None


# ============================================================================
# v5: Tiled-Fused Soft-DTW (32x32 Warp-Tiled IO-Aware Fused Forward & Backward)
# ============================================================================

class _SoftDTWFlashFunction(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, y: torch.Tensor, gamma: float, local_norm: bool, centered: bool) -> torch.Tensor:
        ctx.local_norm = local_norm
        ext = _get_cuda_ext()
        swapped = x.size(1) > y.size(1)
        first = y.contiguous() if swapped else x.contiguous()
        second = x.contiguous() if swapped else y.contiguous()
        need_grad = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
        forward = ext.forward_flash_a if centered else ext.forward_flash
        out, R = forward(first, second, float(gamma), need_grad)
        if need_grad:
            ctx.save_for_backward(first, second, R)
        ctx.gamma = float(gamma)
        ctx.swapped = swapped
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        ext = _get_cuda_ext()
        first, second, R = ctx.saved_tensors
        if ctx.swapped:
            need_first = bool(ctx.needs_input_grad[1])
            need_second = bool(ctx.needs_input_grad[0])
        else:
            need_first = bool(ctx.needs_input_grad[0])
            need_second = bool(ctx.needs_input_grad[1])

        backward = ext.backward_flash_norm if ctx.local_norm else ext.backward_flash
        g_first, g_second = backward(
            first, second, R, grad_out.contiguous(), ctx.gamma, need_first, need_second
        )
        if ctx.swapped:
            gx = g_second if need_second else None
            gy = g_first if need_first else None
        else:
            gx = g_first if need_first else None
            gy = g_second if need_second else None
        return gx, gy, None, None, None


# ============================================================================
# Public Functional & nn.Module APIs
# ============================================================================

BackendType = Literal["pytorch", "global", "shared", "fused", "tiled", "tiled_fused", "flash", "v5_base", "v5_norm", "v5_a"]


def soft_dtw_from_dist(
    D: torch.Tensor,
    gamma: float = 1.0,
    backend: Literal["pytorch", "global", "shared", "tiled"] = "tiled",
) -> torch.Tensor:
    """Compute Soft-DTW from precomputed pairwise distance matrix D [B, M, N]."""
    if backend == "pytorch":
        return soft_dtw_from_dist_pytorch(D, gamma)
    if backend == "global":
        return _SoftDTWGlobalFunction.apply(D, gamma)
    if backend == "shared":
        return _SoftDTWSharedFunction.apply(D, gamma)
    if backend == "tiled":
        return _SoftDTWTiledFunction.apply(D, gamma)
    raise ValueError(f"Unsupported distance-matrix backend: {backend}")


def soft_dtw_fused_forward(x: torch.Tensor, y: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """
    v3 IO-Aware Fused Forward (inference/retrieval mode):
    Computes Soft-DTW(x, y) directly from x [B, M, C] and y [B, N, C] without
    materializing the B x M x N distance matrix D or DP table R in HBM.
    """
    ext = _get_cuda_ext()
    if x.size(1) > y.size(1):
        x, y = y, x
    return ext.forward_fused(x.contiguous(), y.contiguous(), float(gamma))


def soft_dtw_tiled_fused(
    x: torch.Tensor, y: torch.Tensor, gamma: float = 1.0, *, local_norm: bool = False,
    centered: bool = False,
) -> torch.Tensor:
    """
    v5 Tiled-Fused Soft-DTW (differentiable IO-aware 32x32 warp-tiled forward & backward):
    - local_norm=True selects normalized backward. centered=True also selects strategy A.
    - Both default to False to preserve the legacy v5 callable.
    - Inference (torch.no_grad): 0 MB intermediate HBM allocation (no D, no R).
    - Training (requires_grad): allocates ONLY R [B, M, N] (no D, no E, no grad_D),
      accumulating exact race-free gradients directly into grad_X and grad_Y.
    """
    if not (x.requires_grad or y.requires_grad) or not torch.is_grad_enabled():
        ext = _get_cuda_ext()
        if x.size(1) > y.size(1):
            x, y = y, x
        forward = ext.forward_flash_a if centered else ext.forward_flash
        out, _ = forward(x.contiguous(), y.contiguous(), float(gamma), False)
        return out
    return _SoftDTWFlashFunction.apply(x, y, float(gamma), local_norm or centered, centered)


def soft_dtw_v5_norm(x: torch.Tensor, y: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """Fused v5 with local softmax gradient propagation, inspired by Flash-SoftDTW."""
    return soft_dtw_tiled_fused(x, y, gamma, local_norm=True)


def soft_dtw_v5_a(x: torch.Tensor, y: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """v5-A: centered forward softmin with the normalized v5-N backward."""
    return soft_dtw_tiled_fused(x, y, gamma, centered=True)


# Backward-compatible alias
soft_dtw_flash = soft_dtw_tiled_fused


class SoftDTWLoss(nn.Module):
    """
    Drop-in PyTorch Soft-DTW Loss module for time-series models.

    Args:
        gamma: Soft-min smoothing parameter (> 0). Smaller gamma approaches hard DTW.
        backend: 'pytorch' (v0), 'global' (v1), 'shared' (v2), 'fused' (v3, forward-only),
                 'tiled' (v4), 'v5_base' (also 'flash' and 'tiled_fused'),
                 'v5_norm' (original forward, normalized backward), or 'v5_a' (default).
        normalize: If True, computes Soft-DTW divergence:
                   sdtw(x, y) - 0.5 * (sdtw(x, x) + sdtw(y, y)) >= 0.
        reduction: 'mean', 'sum', or 'none'.
    """

    def __init__(
        self,
        gamma: float = 1.0,
        backend: BackendType = "v5_a",
        normalize: bool = False,
        reduction: Literal["mean", "sum", "none"] = "mean",
    ) -> None:
        super().__init__()
        if gamma <= 0:
            raise ValueError("gamma must be > 0")
        self.gamma = float(gamma)
        self.backend = backend
        self.normalize = normalize
        self.reduction = reduction

    def _compute_pair(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.backend == "v5_a":
            return soft_dtw_v5_a(x, y, self.gamma)
        if self.backend == "v5_norm":
            return soft_dtw_v5_norm(x, y, self.gamma)
        if self.backend in ("tiled_fused", "flash", "v5_base"):
            return soft_dtw_tiled_fused(x, y, self.gamma)
        if self.backend == "fused":
            if x.requires_grad or y.requires_grad:
                raise RuntimeError(
                    "backend='fused' (v3) is forward-only (IO-aware inference). "
                    "Use backend='flash' (v5) or 'tiled' (v4) for training with gradients."
                )
            return soft_dtw_fused_forward(x, y, self.gamma)
        D = pairwise_sq_euclidean(x, y)
        return soft_dtw_from_dist(D, self.gamma, backend=self.backend)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.normalize:
            xy = self._compute_pair(x, y)
            xx = self._compute_pair(x, x)
            yy = self._compute_pair(y, y)
            loss = xy - 0.5 * (xx + yy)
        else:
            loss = self._compute_pair(x, y)

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "none":
            return loss
        raise ValueError(f"Unknown reduction: {self.reduction}")
