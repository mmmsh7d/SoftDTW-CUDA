"""
Correctness and gradient verification suite for CUDA Soft-DTW (v0/v1/v2/v3/v4/v5).
Checks:
  1. Forward numerical accuracy across square, rectangular (M < N and M > N),
     edge cases (M=1, N=1), multi-chunk channels (C=19 > 16), and non-multiples of 32.
  2. Backward gradient consistency (v1, v2, v4, v5 Flash-SoftDTW vs v0 exact autograd)
     in both FP32 and exact FP64 (< 1e-10).
  3. torch.autograd.gradcheck (FP64 finite-difference verification) across all backends,
     including cross-32x32-tile boundaries (33x35) and multi-chunk feature dims (C=19).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.autograd import gradcheck

# Ensure project root is importable when executed as `python tests/test_correctness.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soft_dtw import (
    SoftDTWLoss,
    pairwise_sq_euclidean,
    soft_dtw_flash,
    soft_dtw_v5_a,
    soft_dtw_from_dist,
    soft_dtw_fused_forward,
)


def test_forward_and_backward_equivalence():
    print("[1/3] Checking forward & backward equivalence (v1, v2, v3, v4, v5 Flash vs v0 PyTorch)...")
    device = torch.device("cuda")
    torch.manual_seed(42)

    cases = [
        (2, 1, 1, 3, 1.0),      # edge case 1x1
        (2, 1, 7, 4, 0.5),      # edge case 1xN
        (2, 7, 1, 4, 0.5),      # edge case Mx1
        (4, 16, 16, 4, 1.0),    # square small
        (4, 13, 29, 8, 0.25),   # rectangular M < N, small gamma
        (4, 31, 17, 6, 2.0),    # rectangular M > N (triggers swap/transpose)
        (2, 33, 33, 4, 1.0),    # non-multiple of 32 (partial edge tiles 32x1 / 1x32 / 1x1)
        (2, 35, 33, 19, 1.0),   # M > N + cross-tile + multi-chunk feature C=19 (16 + 3)!
        (2, 48, 48, 16, 1.0),   # medium multi-tile
        (2, 65, 97, 8, 1.0),    # multi-tile rectangular (3x4 tiles)
    ]

    for B, M, N, C, gamma in cases:
        x = torch.randn(B, M, C, device=device, dtype=torch.float32)
        y = torch.randn(B, N, C, device=device, dtype=torch.float32)

        # v0 reference
        x0, y0 = x.clone().requires_grad_(True), y.clone().requires_grad_(True)
        out0 = SoftDTWLoss(gamma=gamma, backend="pytorch", reduction="none")(x0, y0)
        out0.sum().backward()

        # v1 global
        x1, y1 = x.clone().requires_grad_(True), y.clone().requires_grad_(True)
        out1 = SoftDTWLoss(gamma=gamma, backend="global", reduction="none")(x1, y1)
        out1.sum().backward()

        # v2 shared
        x2, y2 = x.clone().requires_grad_(True), y.clone().requires_grad_(True)
        out2 = SoftDTWLoss(gamma=gamma, backend="shared", reduction="none")(x2, y2)
        out2.sum().backward()

        # v4 tiled coalesced + warp shuffle
        x4, y4 = x.clone().requires_grad_(True), y.clone().requires_grad_(True)
        out4 = SoftDTWLoss(gamma=gamma, backend="tiled", reduction="none")(x4, y4)
        out4.sum().backward()

        # v5 Flash-SoftDTW (IO-aware 32x32 fused forward + direct grad_X/grad_Y backward)
        x5, y5 = x.clone().requires_grad_(True), y.clone().requires_grad_(True)
        out5 = SoftDTWLoss(gamma=gamma, backend="flash", reduction="none")(x5, y5)
        out5.sum().backward()

        # Eval mode (no_grad) checks
        with torch.no_grad():
            D_eval = pairwise_sq_euclidean(x, y)
            out2_eval = soft_dtw_from_dist(D_eval, gamma=gamma, backend="shared")
            out4_eval = soft_dtw_from_dist(D_eval, gamma=gamma, backend="tiled")
            out3_eval = soft_dtw_fused_forward(x, y, gamma=gamma)
            out5_eval = soft_dtw_flash(x, y, gamma=gamma)

        assert torch.allclose(out0, out1, atol=1e-4, rtol=1e-4), f"v1 fwd mismatch on {(B, M, N, C, gamma)}"
        assert torch.allclose(out0, out2, atol=1e-4, rtol=1e-4), f"v2 fwd mismatch on {(B, M, N, C, gamma)}"
        assert torch.allclose(out0, out4, atol=1e-4, rtol=1e-4), f"v4 fwd mismatch on {(B, M, N, C, gamma)}"
        assert torch.allclose(out0, out5, atol=5e-4, rtol=1e-4), f"v5 flash fwd mismatch on {(B, M, N, C, gamma)}"
        assert torch.allclose(out0, out2_eval, atol=1e-4, rtol=1e-4), f"v2 eval mismatch on {(B, M, N, C, gamma)}"
        assert torch.allclose(out0, out4_eval, atol=1e-4, rtol=1e-4), f"v4 eval mismatch on {(B, M, N, C, gamma)}"
        assert torch.allclose(out0, out3_eval, atol=5e-4, rtol=1e-4), f"v3 fused mismatch on {(B, M, N, C, gamma)}"
        assert torch.allclose(out3_eval, out5_eval, atol=1e-4, rtol=1e-5), f"v3 vs v5 eval mismatch on {(B, M, N, C, gamma)}"

        # v1, v2, and v4 operate on identical precomputed D
        assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5), f"v1 vs v2 grad_x mismatch on {(B, M, N, C, gamma)}"
        assert torch.allclose(y1.grad, y2.grad, atol=1e-5, rtol=1e-5), f"v1 vs v2 grad_y mismatch on {(B, M, N, C, gamma)}"
        assert torch.allclose(x1.grad, x4.grad, atol=1e-5, rtol=1e-5), f"v1 vs v4 grad_x mismatch on {(B, M, N, C, gamma)}"
        assert torch.allclose(y1.grad, y4.grad, atol=1e-5, rtol=1e-5), f"v1 vs v4 grad_y mismatch on {(B, M, N, C, gamma)}"

        # Compare against v0 PyTorch autograd (allowing ~1e-3 FP32 logsumexp vs DP difference)
        assert torch.allclose(x0.grad, x1.grad, atol=5e-3, rtol=2e-3), f"v1 grad_x mismatch on {(B, M, N, C, gamma)}"
        assert torch.allclose(y0.grad, y1.grad, atol=5e-3, rtol=2e-3), f"v1 grad_y mismatch on {(B, M, N, C, gamma)}"
        assert torch.allclose(x0.grad, x5.grad, atol=5e-3, rtol=2e-3), (
            f"v5 flash grad_x mismatch on {(B, M, N, C, gamma)}: max_diff={(x0.grad - x5.grad).abs().max().item():.3e}"
        )
        assert torch.allclose(y0.grad, y5.grad, atol=5e-3, rtol=2e-3), (
            f"v5 flash grad_y mismatch on {(B, M, N, C, gamma)}: max_diff={(y0.grad - y5.grad).abs().max().item():.3e}"
        )

    # Exact FP64 equivalence check on (2, 48, 35, C=19) -> tests M>N swap + multi-tile + multi-chunk C=19!
    for shape_cfg in [(2, 48, 48, 16), (2, 48, 35, 19)]:
        B64, M64, N64, C64 = shape_cfg
        x64 = torch.randn(B64, M64, C64, device=device, dtype=torch.float64)
        y64 = torch.randn(B64, N64, C64, device=device, dtype=torch.float64)
        x64_0, y64_0 = x64.clone().requires_grad_(True), y64.clone().requires_grad_(True)
        out64_0 = SoftDTWLoss(gamma=1.0, backend="pytorch", reduction="none")(x64_0, y64_0)
        out64_0.sum().backward()
        for bname in ("global", "shared", "tiled", "flash"):
            xb, yb = x64.clone().requires_grad_(True), y64.clone().requires_grad_(True)
            out64_b = SoftDTWLoss(gamma=1.0, backend=bname, reduction="none")(xb, yb)
            out64_b.sum().backward()
            max_fwd_err = (out64_0 - out64_b).abs().max().item()
            max_grad_err = max((x64_0.grad - xb.grad).abs().max().item(), (y64_0.grad - yb.grad).abs().max().item())
            print(f"  FP64 exactness {shape_cfg} [{bname:>6}]: fwd_diff={max_fwd_err:.2e}, grad_diff={max_grad_err:.2e}")
            assert max_fwd_err < 1e-10
            assert max_grad_err < 1e-9

    print("  PASS: All forward & backward outputs (v1-v5) match PyTorch reference (FP32 & exact FP64).")


def test_long_sequence_strided_wavefront():
    print("[2/3] Checking long sequence (M=1280 > 1024 threads, strided wavefront & extended SMEM)...")
    device = torch.device("cuda")
    torch.manual_seed(7)
    B, M, N, C, gamma = 2, 1280, 1280, 16, 1.0
    x = torch.randn(B, M, C, device=device, dtype=torch.float32)
    y = torch.randn(B, N, C, device=device, dtype=torch.float32)

    x1, y1 = x.clone().requires_grad_(True), y.clone().requires_grad_(True)
    out1 = SoftDTWLoss(gamma=gamma, backend="global", reduction="none")(x1, y1)
    out1.sum().backward()

    x4, y4 = x.clone().requires_grad_(True), y.clone().requires_grad_(True)
    out4 = SoftDTWLoss(gamma=gamma, backend="tiled", reduction="none")(x4, y4)
    out4.sum().backward()

    x5, y5 = x.clone().requires_grad_(True), y.clone().requires_grad_(True)
    out5 = SoftDTWLoss(gamma=gamma, backend="flash", reduction="none")(x5, y5)
    out5.sum().backward()

    with torch.no_grad():
        out3 = soft_dtw_fused_forward(x, y, gamma=gamma)
        out5_eval = soft_dtw_flash(x, y, gamma=gamma)

    print(
        f"  M=1280 max diffs -> v4_fwd: {(out1 - out4).abs().max().item():.2e}, "
        f"v5_fwd: {(out3 - out5).abs().max().item():.2e}, "
        f"v5_eval: {(out3 - out5_eval).abs().max().item():.2e}, "
        f"v4_grad_x: {(x1.grad - x4.grad).abs().max().item():.2e}, "
        f"v5_grad_x: {(x1.grad - x5.grad).abs().max().item():.2e}"
    )

    assert torch.allclose(out1, out4, atol=1e-3, rtol=1e-4)
    assert torch.allclose(out3, out5, atol=1e-3, rtol=1e-4)
    assert torch.allclose(out3, out5_eval, atol=1e-4, rtol=1e-5)
    assert torch.allclose(x1.grad, x4.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(x1.grad, x5.grad, atol=5e-3, rtol=2e-3)
    assert torch.allclose(y1.grad, y5.grad, atol=5e-3, rtol=2e-3)
    print("  PASS: Long-sequence (M=1280) matches across v1/v3/v4/v5.")


def test_gradcheck_fp64():
    print("[3/3] Running torch.autograd.gradcheck in FP64 (finite-difference gradient test)...")
    device = torch.device("cuda")
    torch.manual_seed(123)

    for backend in ("global", "shared", "tiled"):
        for (M, N) in [(6, 6), (5, 9), (9, 5), (33, 35)]:
            if (M, N) == (33, 35) and backend != "tiled":
                continue
            D = torch.rand(1 if M > 16 else 2, M, N, device=device, dtype=torch.float64, requires_grad=True)
            ok_d = gradcheck(lambda d: soft_dtw_from_dist(d, gamma=0.7, backend=backend), (D,), eps=1e-6, atol=1e-4)
            assert ok_d, f"gradcheck failed on D for backend={backend}, shape={(M, N)}"

    # End-to-end (X, Y) gradcheck including normalize=True (self-alignment sdtw(x, x)) for v4 & v5 Flash!
    for backend in ("tiled", "flash", "v5_norm", "v5_a"):
        for (B, M, N, C, norm) in [
            (2, 6, 6, 3, True),
            (2, 5, 9, 4, False),
            (2, 9, 5, 4, True),
            (1, 33, 35, 3, False),   # cross-32x32-tile boundary
            (1, 10, 12, 19, False),  # multi-chunk feature C=19 (16+3)
        ]:
            x = torch.randn(B, M, C, device=device, dtype=torch.float64, requires_grad=True)
            y = torch.randn(B, N, C, device=device, dtype=torch.float64, requires_grad=True)
            loss_fn = SoftDTWLoss(gamma=0.7, backend=backend, normalize=norm, reduction="none")
            ok_xy = gradcheck(loss_fn, (x, y), eps=1e-6, atol=1e-4)
            assert ok_xy, f"gradcheck failed on (X, Y) for backend={backend}, cfg={(B, M, N, C, norm)}"

    print("  PASS: FP64 finite-difference gradcheck passed for global (v1), shared (v2), tiled (v4), v5, v5-N and v5-A!")


def test_v5_local_norm():
    """Both orientations, tile edges, one-sided gradients and divergence."""
    torch.manual_seed(21)
    for m, n, c, g in [(1, 35, 3, 0.5), (38, 1, 1, 1.), (32, 32, 4, 1.),
                        (33, 35, 19, 0.5), (65, 34, 3, 1.), (65, 66, 17, 0.03)]:
        x, y = [torch.randn(2, l, c, dtype=torch.double, device="cuda",
                            requires_grad=True) for l in (m, n)]
        seed = x.new_tensor([0.35, -1.1])
        def pair(backend, a=x, b=y):
            return SoftDTWLoss(gamma=g, backend=backend, reduction="none")(a, b)
        ref = pair("pytorch")
        grad = torch.autograd.grad(ref, (x, y), seed)
        base = pair("v5_base")
        assert torch.equal(base, pair("flash")) and torch.equal(base, pair("tiled_fused"))
        for backend in ("v5_base", "v5_norm", "v5_a"):
            out = pair(backend)
            if backend != "v5_a":
                assert torch.equal(base, out)
            with torch.no_grad():
                torch.testing.assert_close(out, pair(backend), atol=1e-10, rtol=0)
            torch.testing.assert_close(out, ref, atol=1e-7, rtol=0)
            torch.testing.assert_close(torch.autograd.grad(out, (x, y), seed), grad, atol=1e-7, rtol=0)
        for backend in ("v5_norm", "v5_a"):
            for i, args in enumerate(((x, y.detach()), (x.detach(), y))):
                got = torch.autograd.grad(pair(backend, *args), args[i], seed)[0]
                torch.testing.assert_close(got, grad[i], atol=1e-7, rtol=0)
        if m == 33:
            assert gradcheck(SoftDTWLoss(gamma=g, reduction="none"), (x, y), fast_mode=True)
    assert SoftDTWLoss().backend == "v5_a"
    a, b = [torch.randn(2, l, 3, dtype=torch.double, device="cuda",
                        requires_grad=True) for l in (5, 4)]
    assert gradcheck(SoftDTWLoss(normalize=True), (a, b), fast_mode=True)
    print("  PASS: v5_a, v5_norm, v5_base, legacy aliases, one-sided gradients and divergence")


def test_v5_a_small_gamma():
    """The default must use A during both inference and training, including swapped inputs."""
    torch.manual_seed(20261224)
    x, y = [torch.randn(3, n, 19, device="cuda", requires_grad=True) for n in (67, 35)]
    for g in (0.1, 0.01, 0.001):
        loss = SoftDTWLoss(gamma=g, reduction="none")
        z = loss(x, y)
        gx, gy = torch.autograd.grad(z.sum(), (x, y))
        assert all(torch.isfinite(v).all() for v in (z, gx, gy))
        with torch.no_grad():
            assert torch.equal(z, loss(x, y))
            assert torch.equal(z, soft_dtw_v5_a(x, y, g))
            ref = SoftDTWLoss(gamma=g, backend="pytorch", reduction="none")(x.double(), y.double())
            torch.testing.assert_close(z.double(), ref, rtol=2e-6, atol=1e-5)
    # A single path has a zero softmin correction. Centering leaves the
    # cumulative cost unchanged when all distances after the first are zero.
    a = torch.zeros(1, 1, 1, device="cuda", requires_grad=True)
    b = torch.tensor([[[200.], [100.], [0.]]], device="cuda", requires_grad=True)
    z = SoftDTWLoss(gamma=0.001)(a, b)
    assert z.item() == 50000.0
    assert z.item() != SoftDTWLoss(gamma=0.001, backend="v5_norm")(a, b).item()
    dx, dy = torch.autograd.grad(z, (a, b))
    torch.testing.assert_close(dx, torch.full_like(a, -600.))
    torch.testing.assert_close(dy, 2 * b)
    print("  PASS: v5-A FP32 small gamma and single-path regression")


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA device required to run GPU kernel tests.")
    print(f"Running on GPU: {torch.cuda.get_device_name(0)}")
    test_forward_and_backward_equivalence()
    test_long_sequence_strided_wavefront()
    test_gradcheck_fp64()
    test_v5_local_norm()
    test_v5_a_small_gamma()
    print("\nALL TESTS PASSED SUCCESSFULLY!")
