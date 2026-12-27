#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <math_constants.h>
#include <algorithm>

namespace {

template <typename scalar_t>
__device__ __forceinline__ scalar_t pos_inf();

template <>
__device__ __forceinline__ float pos_inf<float>() {
    return CUDART_INF_F;
}

template <>
__device__ __forceinline__ double pos_inf<double>() {
    return CUDART_INF;
}

__device__ __forceinline__ float fast_exp(float x) { return expf(x); }
__device__ __forceinline__ double fast_exp(double x) { return exp(x); }

__device__ __forceinline__ float fast_log(float x) { return logf(x); }
__device__ __forceinline__ double fast_log(double x) { return log(x); }

template <typename scalar_t>
__device__ __forceinline__ scalar_t softmin3(
    scalar_t a, scalar_t b, scalar_t c, scalar_t inv_gamma, scalar_t gamma) {
    scalar_t x0 = -a * inv_gamma;
    scalar_t x1 = -b * inv_gamma;
    scalar_t x2 = -c * inv_gamma;
    scalar_t m = x0 > x1 ? x0 : x1;
    m = m > x2 ? m : x2;
    scalar_t sum = fast_exp(x0 - m) + fast_exp(x1 - m) + fast_exp(x2 - m);
    return -gamma * (m + fast_log(sum));
}

// ============================================================================
// v1: Global Memory Anti-Diagonal Wavefront (Forward & Backward)
// ============================================================================

template <typename scalar_t>
__global__ void soft_dtw_forward_global_kernel(
    const scalar_t* __restrict__ D,
    scalar_t* __restrict__ R,
    scalar_t* __restrict__ out,
    int M, int N,
    scalar_t gamma, scalar_t inv_gamma) {
    const int b = blockIdx.x;
    const size_t stride = static_cast<size_t>(M) * N;
    const scalar_t* Db = D + b * stride;
    scalar_t* Rb = R + b * stride;
    const scalar_t INF = pos_inf<scalar_t>();

    const int n_passes = M + N - 1;
    for (int p = 0; p < n_passes; ++p) {
        const int i_min = max(0, p - (N - 1));
        const int i_max = min(M - 1, p);
        const int diag_len = i_max - i_min + 1;

        for (int t = threadIdx.x; t < diag_len; t += blockDim.x) {
            const int i = i_min + t;
            const int j = p - i;

            const scalar_t r_up   = (i > 0) ? Rb[(i - 1) * N + j] : INF;
            const scalar_t r_left = (j > 0) ? Rb[i * N + (j - 1)] : INF;
            const scalar_t r_diag = (i > 0 && j > 0)
                                        ? Rb[(i - 1) * N + (j - 1)]
                                        : ((i == 0 && j == 0) ? static_cast<scalar_t>(0) : INF);

            const scalar_t r_val = Db[i * N + j] + softmin3(r_diag, r_up, r_left, inv_gamma, gamma);
            Rb[i * N + j] = r_val;

            if (i == M - 1 && j == N - 1) {
                out[b] = r_val;
            }
        }
        __syncthreads();
    }
}

template <typename scalar_t>
__global__ void soft_dtw_backward_global_kernel(
    const scalar_t* __restrict__ D,
    const scalar_t* __restrict__ R,
    const scalar_t* __restrict__ grad_out,
    scalar_t* __restrict__ E,
    scalar_t* __restrict__ grad_D,
    int M, int N,
    scalar_t inv_gamma) {
    const int b = blockIdx.x;
    const size_t stride = static_cast<size_t>(M) * N;
    const scalar_t* Db = D + b * stride;
    const scalar_t* Rb = R + b * stride;
    scalar_t* Eb = E + b * stride;
    scalar_t* gDb = grad_D + b * stride;
    const scalar_t g_out = grad_out[b];

    const int n_passes = M + N - 1;
    for (int p = n_passes - 1; p >= 0; --p) {
        const int i_min = max(0, p - (N - 1));
        const int i_max = min(M - 1, p);
        const int diag_len = i_max - i_min + 1;

        for (int t = threadIdx.x; t < diag_len; t += blockDim.x) {
            const int i = i_min + t;
            const int j = p - i;
            scalar_t e_val = static_cast<scalar_t>(0);

            if (i == M - 1 && j == N - 1) {
                e_val = static_cast<scalar_t>(1);
            } else {
                const scalar_t r_cur = Rb[i * N + j];
                if (i + 1 < M) {
                    const int idx = (i + 1) * N + j;
                    const scalar_t arg = min(static_cast<scalar_t>(0), (Rb[idx] - Db[idx] - r_cur) * inv_gamma);
                    e_val += fast_exp(arg) * Eb[idx];
                }
                if (j + 1 < N) {
                    const int idx = i * N + (j + 1);
                    const scalar_t arg = min(static_cast<scalar_t>(0), (Rb[idx] - Db[idx] - r_cur) * inv_gamma);
                    e_val += fast_exp(arg) * Eb[idx];
                }
                if (i + 1 < M && j + 1 < N) {
                    const int idx = (i + 1) * N + (j + 1);
                    const scalar_t arg = min(static_cast<scalar_t>(0), (Rb[idx] - Db[idx] - r_cur) * inv_gamma);
                    e_val += fast_exp(arg) * Eb[idx];
                }
            }

            Eb[i * N + j] = e_val;
            gDb[i * N + j] = g_out * e_val;
        }
        __syncthreads();
    }
}

// ============================================================================
// v2: Shared Memory 3-Diagonal Rolling Wavefront (Forward & Backward)
//   - Requires M <= N (wrapper transposes D when M > N).
//   - Forward: eliminates all 3x global reads of R; when SAVE_R=false (eval),
//     also eliminates writing R to global memory.
//   - Backward: rolls BOTH E and Q = R - D across 3 shared memory buffers,
//     cutting global memory traffic from 11 accesses/cell down to 3 accesses/cell
//     and eliminating the global E buffer allocation completely.
// ============================================================================

template <typename scalar_t, bool SAVE_R>
__global__ void soft_dtw_forward_shared_kernel(
    const scalar_t* __restrict__ D,
    scalar_t* __restrict__ R,
    scalar_t* __restrict__ out,
    int M, int N,
    scalar_t gamma, scalar_t inv_gamma) {
    extern __shared__ unsigned char smem_raw[];
    scalar_t* smem = reinterpret_cast<scalar_t*>(smem_raw);
    scalar_t* buf[3] = { smem, smem + M, smem + 2 * M };

    const int b = blockIdx.x;
    const size_t stride = static_cast<size_t>(M) * N;
    const scalar_t* Db = D + b * stride;
    scalar_t* Rb = SAVE_R ? (R + b * stride) : nullptr;
    const scalar_t INF = pos_inf<scalar_t>();

    const int n_passes = M + N - 1;
    for (int p = 0; p < n_passes; ++p) {
        scalar_t* curr  = buf[p % 3];
        scalar_t* prev1 = buf[(p + 2) % 3];
        scalar_t* prev2 = buf[(p + 1) % 3];

        const int i_min = max(0, p - (N - 1));
        const int i_max = min(M - 1, p);
        const int diag_len = i_max - i_min + 1;

        for (int t = threadIdx.x; t < diag_len; t += blockDim.x) {
            const int i = i_min + t;
            const int j = p - i;

            const scalar_t r_up   = (i > 0) ? prev1[i - 1] : INF;
            const scalar_t r_left = (j > 0) ? prev1[i]     : INF;
            const scalar_t r_diag = (i > 0 && j > 0)
                                        ? prev2[i - 1]
                                        : ((i == 0 && j == 0) ? static_cast<scalar_t>(0) : INF);

            const scalar_t r_val = Db[i * N + j] + softmin3(r_diag, r_up, r_left, inv_gamma, gamma);
            curr[i] = r_val;

            if constexpr (SAVE_R) {
                Rb[i * N + j] = r_val;
            }
            if (i == M - 1 && j == N - 1) {
                out[b] = r_val;
            }
        }
        __syncthreads();
    }
}

template <typename scalar_t>
__global__ void soft_dtw_backward_shared_kernel(
    const scalar_t* __restrict__ D,
    const scalar_t* __restrict__ R,
    const scalar_t* __restrict__ grad_out,
    scalar_t* __restrict__ grad_D,
    int M, int N,
    scalar_t inv_gamma) {
    extern __shared__ unsigned char smem_raw[];
    scalar_t* smem = reinterpret_cast<scalar_t*>(smem_raw);
    scalar_t* E_buf[3] = { smem,           smem + M,     smem + 2 * M };
    scalar_t* Q_buf[3] = { smem + 3 * M,   smem + 4 * M, smem + 5 * M };

    const int b = blockIdx.x;
    const size_t stride = static_cast<size_t>(M) * N;
    const scalar_t* Db = D + b * stride;
    const scalar_t* Rb = R + b * stride;
    scalar_t* gDb = grad_D + b * stride;
    const scalar_t g_out = grad_out[b];

    const int n_passes = M + N - 1;
    for (int p = n_passes - 1; p >= 0; --p) {
        const int s_curr = p % 3;
        const int s_n1   = (p + 1) % 3;
        const int s_n2   = (p + 2) % 3;

        scalar_t* E_curr = E_buf[s_curr];
        scalar_t* E_n1   = E_buf[s_n1];
        scalar_t* E_n2   = E_buf[s_n2];
        scalar_t* Q_curr = Q_buf[s_curr];
        scalar_t* Q_n1   = Q_buf[s_n1];
        scalar_t* Q_n2   = Q_buf[s_n2];

        const int i_min = max(0, p - (N - 1));
        const int i_max = min(M - 1, p);
        const int diag_len = i_max - i_min + 1;

        for (int t = threadIdx.x; t < diag_len; t += blockDim.x) {
            const int i = i_min + t;
            const int j = p - i;
            const int idx = i * N + j;

            // Single read of R[i, j] and D[i, j] from global memory!
            const scalar_t r_cur = Rb[idx];
            const scalar_t d_cur = Db[idx];
            scalar_t e_val = static_cast<scalar_t>(0);

            if (i == M - 1 && j == N - 1) {
                e_val = static_cast<scalar_t>(1);
            } else {
                if (i + 1 < M) {
                    const scalar_t arg = min(static_cast<scalar_t>(0), (Q_n1[i + 1] - r_cur) * inv_gamma);
                    e_val += fast_exp(arg) * E_n1[i + 1];
                }
                if (j + 1 < N) {
                    const scalar_t arg = min(static_cast<scalar_t>(0), (Q_n1[i] - r_cur) * inv_gamma);
                    e_val += fast_exp(arg) * E_n1[i];
                }
                if (i + 1 < M && j + 1 < N) {
                    const scalar_t arg = min(static_cast<scalar_t>(0), (Q_n2[i + 1] - r_cur) * inv_gamma);
                    e_val += fast_exp(arg) * E_n2[i + 1];
                }
            }

            E_curr[i] = e_val;
            Q_curr[i] = r_cur - d_cur;
            gDb[idx] = g_out * e_val;
        }
        __syncthreads();
    }
}

// ============================================================================
// v3: IO-Aware Fused Distance + Soft-DTW Forward ("Flash-SoftDTW")
//   - Computes squared Euclidean distance ||X[b, i] - Y[b, j]||^2 on-the-fly
//     inside the rolling wavefront kernel.
//   - Never allocates or materializes D [B, M, N] or R [B, M, N] in HBM.
//   - When X[b] and Y[b] fit in Shared Memory, stages both on-chip once.
// ============================================================================

template <typename scalar_t, bool CACHE_XY_IN_SMEM>
__global__ void soft_dtw_forward_fused_kernel(
    const scalar_t* __restrict__ X,
    const scalar_t* __restrict__ Y,
    scalar_t* __restrict__ out,
    int M, int N, int C,
    scalar_t gamma, scalar_t inv_gamma) {
    extern __shared__ unsigned char smem_raw[];
    scalar_t* smem = reinterpret_cast<scalar_t*>(smem_raw);
    scalar_t* buf[3] = { smem, smem + M, smem + 2 * M };

    const int b = blockIdx.x;
    const scalar_t* Xb_global = X + static_cast<size_t>(b) * M * C;
    const scalar_t* Yb_global = Y + static_cast<size_t>(b) * N * C;

    const scalar_t* X_src = Xb_global;
    const scalar_t* Y_src = Yb_global;

    if constexpr (CACHE_XY_IN_SMEM) {
        scalar_t* Xs = smem + 3 * M;
        scalar_t* Ys = Xs + M * C;
        const int x_elems = M * C;
        const int y_elems = N * C;
        for (int idx = threadIdx.x; idx < x_elems; idx += blockDim.x) {
            Xs[idx] = Xb_global[idx];
        }
        for (int idx = threadIdx.x; idx < y_elems; idx += blockDim.x) {
            Ys[idx] = Yb_global[idx];
        }
        __syncthreads();
        X_src = Xs;
        Y_src = Ys;
    }

    const scalar_t INF = pos_inf<scalar_t>();
    const int n_passes = M + N - 1;

    for (int p = 0; p < n_passes; ++p) {
        scalar_t* curr  = buf[p % 3];
        scalar_t* prev1 = buf[(p + 2) % 3];
        scalar_t* prev2 = buf[(p + 1) % 3];

        const int i_min = max(0, p - (N - 1));
        const int i_max = min(M - 1, p);
        const int diag_len = i_max - i_min + 1;

        for (int t = threadIdx.x; t < diag_len; t += blockDim.x) {
            const int i = i_min + t;
            const int j = p - i;

            // Compute squared Euclidean distance on-the-fly
            scalar_t d_ij = static_cast<scalar_t>(0);
            const scalar_t* xi = X_src + i * C;
            const scalar_t* yj = Y_src + j * C;
            for (int c = 0; c < C; ++c) {
                const scalar_t diff = xi[c] - yj[c];
                d_ij += diff * diff;
            }

            const scalar_t r_up   = (i > 0) ? prev1[i - 1] : INF;
            const scalar_t r_left = (j > 0) ? prev1[i]     : INF;
            const scalar_t r_diag = (i > 0 && j > 0)
                                        ? prev2[i - 1]
                                        : ((i == 0 && j == 0) ? static_cast<scalar_t>(0) : INF);

            const scalar_t r_val = d_ij + softmin3(r_diag, r_up, r_left, inv_gamma, gamma);
            curr[i] = r_val;

            if (i == M - 1 && j == N - 1) {
                out[b] = r_val;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// v4: 32x32 Warp-Tiled Coalesced + Warp-Shuffle (__shfl_up/down_sync)
//   Fixes TWO major bottlenecks diagnosed from RTX 3090 profiling of v1/v2:
//   1. Uncoalesced stride-(N-1) global accesses along anti-diagonals ->
//      replaced by 100% coalesced 128-byte row-wise tile load/store into SMEM
//      with ZERO bank conflicts (tile[32][32] has gcd(31, 32)=1 on anti-diags!).
//   2. High __syncthreads() frequency (M+N-1 barriers) ->
//      reduced by ~32x (only TM+TN-1 barriers), using single-cycle register
//      shuffles (__shfl_up_sync / __shfl_down_sync) inside each 32x32 tile.
// ============================================================================

template <typename scalar_t, bool SAVE_R>
__global__ void soft_dtw_forward_tiled_kernel(
    const scalar_t* __restrict__ D,
    scalar_t* __restrict__ R,
    scalar_t* __restrict__ out,
    int M, int N, int TM, int TN,
    scalar_t gamma, scalar_t inv_gamma) {
    extern __shared__ unsigned char smem_raw[];
    scalar_t* smem = reinterpret_cast<scalar_t*>(smem_raw);

    const int M_pad = TM * 32;
    scalar_t* right_buf = smem;
    scalar_t* bot_buf[2] = { smem + M_pad, smem + 2 * M_pad };
    scalar_t* corner_buf[3] = {
        smem + 3 * M_pad,
        smem + 3 * M_pad + TM,
        smem + 3 * M_pad + 2 * TM
    };
    scalar_t* warp_tiles = smem + 3 * M_pad + 3 * TM;

    const int b = blockIdx.x;
    const size_t stride = static_cast<size_t>(M) * N;
    const scalar_t* Db = D + b * stride;
    scalar_t* Rb = SAVE_R ? (R + b * stride) : nullptr;
    const scalar_t INF = pos_inf<scalar_t>();

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    scalar_t* wtile = warp_tiles + warp_id * 1024;

    const int n_tile_passes = TM + TN - 1;
    for (int P = 0; P < n_tile_passes; ++P) {
        scalar_t* bot_curr     = bot_buf[P & 1];
        scalar_t* bot_prev1    = bot_buf[(P + 1) & 1];
        scalar_t* corner_curr  = corner_buf[P % 3];
        scalar_t* corner_prev2 = corner_buf[(P + 1) % 3];

        const int ti_min = max(0, P - (TN - 1));
        const int ti_max = min(TM - 1, P);
        const int n_tiles = ti_max - ti_min + 1;

        for (int idx = warp_id; idx < n_tiles; idx += num_warps) {
            const int ti = ti_min + idx;
            const int tj = P - ti;
            const int r0 = ti * 32;
            const int c0 = tj * 32;
            const int tile_h = min(32, M - r0);
            const int tile_w = min(32, N - c0);

            // 1. Coalesced row-wise load of D tile into SMEM (0 bank conflicts)
            for (int r = 0; r < tile_h; ++r) {
                if (lane < tile_w) {
                    wtile[r * 32 + lane] = Db[(r0 + r) * N + (c0 + lane)];
                }
            }
            __syncwarp();

            // Load incoming tile borders into registers
            const scalar_t left_in = (tj > 0 && lane < tile_h) ? right_buf[ti * 32 + lane] : INF;
            const scalar_t left_up_in = __shfl_up_sync(0xffffffffu, left_in, 1);
            const scalar_t corner_in = (ti > 0 && tj > 0)
                                           ? corner_prev2[ti - 1]
                                           : ((ti == 0 && tj == 0) ? static_cast<scalar_t>(0) : INF);
            const scalar_t* top_ptr = (ti > 0) ? (bot_prev1 + (ti - 1) * 32) : nullptr;

            // 2. Register-level warp-shuffle anti-diagonal wavefront inside 32x32 tile
            scalar_t r_curr = INF;
            scalar_t prev_up = INF;
            const int n_sub = tile_h + tile_w - 1;

            for (int p = 0; p < n_sub; ++p) {
                const scalar_t shfl_r = __shfl_up_sync(0xffffffffu, r_curr, 1);
                const int c = p - lane;
                if (lane < tile_h && c >= 0 && c < tile_w) {
                    scalar_t r_up, r_left, r_diag;
                    if (lane == 0) {
                        r_up   = (ti > 0) ? top_ptr[c] : INF;
                        r_left = (c == 0) ? left_in : r_curr;
                        r_diag = (c == 0) ? corner_in : prev_up;
                    } else {
                        r_up   = shfl_r;
                        r_left = (c == 0) ? left_in : r_curr;
                        r_diag = (c == 0) ? left_up_in : prev_up;
                    }

                    const scalar_t d_ij = wtile[lane * 32 + c];
                    const scalar_t r_val = d_ij + softmin3(r_diag, r_up, r_left, inv_gamma, gamma);

                    if constexpr (SAVE_R) {
                        wtile[lane * 32 + c] = r_val;
                    }
                    prev_up = r_up;
                    r_curr = r_val;

                    if (lane == 31 && ti + 1 < TM) {
                        bot_curr[ti * 32 + c] = r_val;
                    }
                    if (lane == 31 && c == 31 && ti + 1 < TM && tj + 1 < TN) {
                        corner_curr[ti] = r_val;
                    }
                    if (r0 + lane == M - 1 && c0 + c == N - 1) {
                        out[b] = r_val;
                    }
                }
            }

            // Save rightmost column of this tile for (ti, tj + 1)
            if (tj + 1 < TN && lane < tile_h) {
                right_buf[ti * 32 + lane] = r_curr;
            }

            // 3. Coalesced row-wise store of R tile back to Global Memory
            if constexpr (SAVE_R) {
                __syncwarp();
                for (int r = 0; r < tile_h; ++r) {
                    if (lane < tile_w) {
                        Rb[(r0 + r) * N + (c0 + lane)] = wtile[r * 32 + lane];
                    }
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }
}

template <typename scalar_t>
__global__ void soft_dtw_backward_tiled_kernel(
    const scalar_t* __restrict__ D,
    const scalar_t* __restrict__ R,
    const scalar_t* __restrict__ grad_out,
    scalar_t* __restrict__ grad_D,
    int M, int N, int TM, int TN,
    scalar_t inv_gamma) {
    extern __shared__ unsigned char smem_raw[];
    scalar_t* smem = reinterpret_cast<scalar_t*>(smem_raw);

    const int M_pad = TM * 32;
    scalar_t* E_left_buf = smem;
    scalar_t* E_top_buf[2] = { smem + M_pad, smem + 2 * M_pad };
    scalar_t* Q_left_buf = smem + 3 * M_pad;
    scalar_t* Q_top_buf[2] = { smem + 4 * M_pad, smem + 5 * M_pad };
    scalar_t* E_corner[3] = {
        smem + 6 * M_pad,
        smem + 6 * M_pad + TM,
        smem + 6 * M_pad + 2 * TM
    };
    scalar_t* Q_corner[3] = {
        smem + 6 * M_pad + 3 * TM,
        smem + 6 * M_pad + 4 * TM,
        smem + 6 * M_pad + 5 * TM
    };
    scalar_t* warp_tiles = smem + 6 * M_pad + 6 * TM;

    const int b = blockIdx.x;
    const size_t stride = static_cast<size_t>(M) * N;
    const scalar_t* Db = D + b * stride;
    const scalar_t* Rb = R + b * stride;
    scalar_t* gDb = grad_D + b * stride;
    const scalar_t g_out = grad_out[b];

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    scalar_t* R_tile = warp_tiles + warp_id * 2048;
    scalar_t* D_tile = R_tile + 1024;

    const int n_tile_passes = TM + TN - 1;
    for (int P = n_tile_passes - 1; P >= 0; --P) {
        scalar_t* E_top_curr  = E_top_buf[P & 1];
        scalar_t* E_top_next1 = E_top_buf[(P + 1) & 1];
        scalar_t* Q_top_curr  = Q_top_buf[P & 1];
        scalar_t* Q_top_next1 = Q_top_buf[(P + 1) & 1];

        scalar_t* E_cor_curr  = E_corner[P % 3];
        scalar_t* E_cor_next2 = E_corner[(P + 2) % 3];
        scalar_t* Q_cor_curr  = Q_corner[P % 3];
        scalar_t* Q_cor_next2 = Q_corner[(P + 2) % 3];

        const int ti_min = max(0, P - (TN - 1));
        const int ti_max = min(TM - 1, P);
        const int n_tiles = ti_max - ti_min + 1;

        for (int idx = warp_id; idx < n_tiles; idx += num_warps) {
            const int ti = ti_min + idx;
            const int tj = P - ti;
            const int r0 = ti * 32;
            const int c0 = tj * 32;
            const int tile_h = min(32, M - r0);
            const int tile_w = min(32, N - c0);

            // 1. Coalesced row-wise load of R and D tiles into SMEM
            for (int r = 0; r < tile_h; ++r) {
                if (lane < tile_w) {
                    const int gidx = (r0 + r) * N + (c0 + lane);
                    R_tile[r * 32 + lane] = Rb[gidx];
                    D_tile[r * 32 + lane] = Db[gidx];
                }
            }
            __syncwarp();

            // Load incoming right / bottom / bottom-right borders
            const scalar_t e_right_in = (tj + 1 < TN && lane < tile_h)
                                            ? E_left_buf[ti * 32 + lane]
                                            : static_cast<scalar_t>(0);
            const scalar_t q_right_in = (tj + 1 < TN && lane < tile_h)
                                            ? Q_left_buf[ti * 32 + lane]
                                            : static_cast<scalar_t>(0);
            const scalar_t e_right_dn_in = __shfl_down_sync(0xffffffffu, e_right_in, 1);
            const scalar_t q_right_dn_in = __shfl_down_sync(0xffffffffu, q_right_in, 1);

            const scalar_t e_cor_in = (ti + 1 < TM && tj + 1 < TN)
                                          ? E_cor_next2[ti + 1]
                                          : static_cast<scalar_t>(0);
            const scalar_t q_cor_in = (ti + 1 < TM && tj + 1 < TN)
                                          ? Q_cor_next2[ti + 1]
                                          : static_cast<scalar_t>(0);
            const scalar_t* E_bot_ptr = (ti + 1 < TM) ? (E_top_next1 + (ti + 1) * 32) : nullptr;
            const scalar_t* Q_bot_ptr = (ti + 1 < TM) ? (Q_top_next1 + (ti + 1) * 32) : nullptr;

            // 2. Reverse register-level warp-shuffle wavefront inside 32x32 tile
            scalar_t e_curr = static_cast<scalar_t>(0);
            scalar_t q_curr = static_cast<scalar_t>(0);
            scalar_t prev_e_dn = static_cast<scalar_t>(0);
            scalar_t prev_q_dn = static_cast<scalar_t>(0);

            const int n_sub = tile_h + tile_w - 1;
            for (int p = n_sub - 1; p >= 0; --p) {
                const scalar_t shfl_e = __shfl_down_sync(0xffffffffu, e_curr, 1);
                const scalar_t shfl_q = __shfl_down_sync(0xffffffffu, q_curr, 1);
                const int c = p - lane;

                if (lane < tile_h && c >= 0 && c < tile_w) {
                    const int gi = r0 + lane;
                    const int gj = c0 + c;
                    const scalar_t r_cur = R_tile[lane * 32 + c];
                    const scalar_t d_cur = D_tile[lane * 32 + c];

                    scalar_t e_dn = static_cast<scalar_t>(0);
                    scalar_t q_dn = static_cast<scalar_t>(0);
                    if (gi + 1 < M) {
                        if (lane + 1 < tile_h) {
                            e_dn = shfl_e;
                            q_dn = shfl_q;
                        } else {
                            e_dn = E_bot_ptr[c];
                            q_dn = Q_bot_ptr[c];
                        }
                    }

                    scalar_t e_val = static_cast<scalar_t>(0);
                    if (gi == M - 1 && gj == N - 1) {
                        e_val = static_cast<scalar_t>(1);
                    } else {
                        if (gi + 1 < M) {
                            const scalar_t arg = min(static_cast<scalar_t>(0), (q_dn - r_cur) * inv_gamma);
                            e_val += fast_exp(arg) * e_dn;
                        }
                        if (gj + 1 < N) {
                            const scalar_t e_rt = (c + 1 < tile_w) ? e_curr : e_right_in;
                            const scalar_t q_rt = (c + 1 < tile_w) ? q_curr : q_right_in;
                            const scalar_t arg = min(static_cast<scalar_t>(0), (q_rt - r_cur) * inv_gamma);
                            e_val += fast_exp(arg) * e_rt;
                        }
                        if (gi + 1 < M && gj + 1 < N) {
                            scalar_t e_dr, q_dr;
                            if (c + 1 < tile_w) {
                                e_dr = prev_e_dn;
                                q_dr = prev_q_dn;
                            } else if (lane + 1 < tile_h) {
                                e_dr = e_right_dn_in;
                                q_dr = q_right_dn_in;
                            } else {
                                e_dr = e_cor_in;
                                q_dr = q_cor_in;
                            }
                            const scalar_t arg = min(static_cast<scalar_t>(0), (q_dr - r_cur) * inv_gamma);
                            e_val += fast_exp(arg) * e_dr;
                        }
                    }

                    const scalar_t q_val = r_cur - d_cur;
                    D_tile[lane * 32 + c] = g_out * e_val;

                    if (lane == 0 && ti > 0) {
                        E_top_curr[ti * 32 + c] = e_val;
                        Q_top_curr[ti * 32 + c] = q_val;
                    }
                    if (lane == 0 && c == 0 && ti > 0 && tj > 0) {
                        E_cor_curr[ti] = e_val;
                        Q_cor_curr[ti] = q_val;
                    }

                    e_curr = e_val;
                    q_curr = q_val;
                    prev_e_dn = e_dn;
                    prev_q_dn = q_dn;
                }
            }

            // Save leftmost column of this tile for (ti, tj - 1)
            if (tj > 0 && lane < tile_h) {
                E_left_buf[ti * 32 + lane] = e_curr;
                Q_left_buf[ti * 32 + lane] = q_curr;
            }

            // 3. Coalesced row-wise store of grad_D tile back to Global Memory
            __syncwarp();
            for (int r = 0; r < tile_h; ++r) {
                if (lane < tile_w) {
                    gDb[(r0 + r) * N + (c0 + lane)] = D_tile[r * 32 + lane];
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }
}

// ============================================================================
// v5: Flash-SoftDTW (32x32 Warp-Tiled IO-Aware Fused Forward & Backward)
//   Unifies v3's IO-aware zero-D-materialization with v4's 32x32 coalesced
//   warp-shuffle architecture:
//   - Forward: Stages 32x16 chunks of X and Y in padded SMEM (stride 17,
//     gcd(17,32)=1 -> 0 bank conflicts), computes D_tile[32][32] via 32-step
//     full-warp SMEM broadcast, then runs register warp-shuffle DP.
//     * Inference (SAVE_R=false): 0 MB intermediate HBM memory!
//     * Training  (SAVE_R=true) : Saves ONLY R (cuts memory by 50% vs v4, 67% vs v1).
//   - Backward: Recomputes D_tile[32][32] on-chip, runs reverse warp-shuffle DP
//     to obtain G_tile = grad_out * E_tile, and accumulates directly into
//     grad_X and grad_Y in HBM WITHOUT materializing grad_D and WITHOUT atomics
//     (tiles on anti-diagonal P = ti + tj have strictly disjoint ti and tj!).
// ============================================================================

template <typename scalar_t, bool SAVE_R>
__global__ void soft_dtw_forward_flash_kernel(
    const scalar_t* __restrict__ X,
    const scalar_t* __restrict__ Y,
    scalar_t* __restrict__ R,
    scalar_t* __restrict__ out,
    int M, int N, int C, int TM, int TN,
    scalar_t gamma, scalar_t inv_gamma) {
    extern __shared__ unsigned char smem_raw[];
    scalar_t* smem = reinterpret_cast<scalar_t*>(smem_raw);

    const int M_pad = TM * 32;
    scalar_t* right_buf = smem;
    scalar_t* bot_buf[2] = { smem + M_pad, smem + 2 * M_pad };
    scalar_t* corner_buf[3] = {
        smem + 3 * M_pad,
        smem + 3 * M_pad + TM,
        smem + 3 * M_pad + 2 * TM
    };
    // Per-warp scratch: 1024 (wtile[32][32]) + 544 (sub[32][17]) = 1568 scalars
    scalar_t* warp_mem = smem + 3 * M_pad + 3 * TM;

    const int b = blockIdx.x;
    const scalar_t* Xb = X + static_cast<size_t>(b) * M * C;
    const scalar_t* Yb = Y + static_cast<size_t>(b) * N * C;
    scalar_t* Rb = SAVE_R ? (R + static_cast<size_t>(b) * M * N) : nullptr;
    const scalar_t INF = pos_inf<scalar_t>();

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    scalar_t* wtile = warp_mem + warp_id * 1568;
    scalar_t* sub   = wtile + 1024;  // [32][17] bank-conflict-free staging buffer

    const int n_tile_passes = TM + TN - 1;
    for (int P = 0; P < n_tile_passes; ++P) {
        scalar_t* bot_curr     = bot_buf[P & 1];
        scalar_t* bot_prev1    = bot_buf[(P + 1) & 1];
        scalar_t* corner_curr  = corner_buf[P % 3];
        scalar_t* corner_prev2 = corner_buf[(P + 1) % 3];

        const int ti_min = max(0, P - (TN - 1));
        const int ti_max = min(TM - 1, P);
        const int n_tiles = ti_max - ti_min + 1;

        for (int idx = warp_id; idx < n_tiles; idx += num_warps) {
            const int ti = ti_min + idx;
            const int tj = P - ti;
            const int r0 = ti * 32;
            const int c0 = tj * 32;
            const int tile_h = min(32, M - r0);
            const int tile_w = min(32, N - c0);

            // 1. On-chip 32x32 squared Euclidean distance micro-kernel (100% coalesced + SMEM broadcast)
            for (int c_base = 0; c_base < C; c_base += 16) {
                const int kc = min(16, C - c_base);
                for (int e = lane; e < tile_h * kc; e += 32) {
                    const int r = e / kc;
                    const int k = e % kc;
                    sub[r * 17 + k] = Xb[(r0 + r) * C + (c_base + k)];
                }
                __syncwarp();

                scalar_t x_reg[16];
                if (lane < tile_h) {
                    for (int k = 0; k < kc; ++k) {
                        x_reg[k] = sub[lane * 17 + k];
                    }
                }
                __syncwarp();

                for (int e = lane; e < tile_w * kc; e += 32) {
                    const int c = e / kc;
                    const int k = e % kc;
                    sub[c * 17 + k] = Yb[(c0 + c) * C + (c_base + k)];
                }
                __syncwarp();

                if (lane < tile_h) {
                    for (int c = 0; c < tile_w; ++c) {
                        scalar_t acc = (c_base == 0) ? static_cast<scalar_t>(0) : wtile[lane * 32 + c];
                        for (int k = 0; k < kc; ++k) {
                            const scalar_t diff = x_reg[k] - sub[c * 17 + k];
                            acc += diff * diff;
                        }
                        wtile[lane * 32 + c] = acc;
                    }
                }
                __syncwarp();
            }

            // 2. Register-level warp-shuffle anti-diagonal wavefront inside 32x32 tile
            const scalar_t left_in = (tj > 0 && lane < tile_h) ? right_buf[ti * 32 + lane] : INF;
            const scalar_t left_up_in = __shfl_up_sync(0xffffffffu, left_in, 1);
            const scalar_t corner_in = (ti > 0 && tj > 0)
                                           ? corner_prev2[ti - 1]
                                           : ((ti == 0 && tj == 0) ? static_cast<scalar_t>(0) : INF);
            const scalar_t* top_ptr = (ti > 0) ? (bot_prev1 + (ti - 1) * 32) : nullptr;

            scalar_t r_curr = INF;
            scalar_t prev_up = INF;
            const int n_sub = tile_h + tile_w - 1;

            for (int p = 0; p < n_sub; ++p) {
                const scalar_t shfl_r = __shfl_up_sync(0xffffffffu, r_curr, 1);
                const int c = p - lane;
                if (lane < tile_h && c >= 0 && c < tile_w) {
                    scalar_t r_up, r_left, r_diag;
                    if (lane == 0) {
                        r_up   = (ti > 0) ? top_ptr[c] : INF;
                        r_left = (c == 0) ? left_in : r_curr;
                        r_diag = (c == 0) ? corner_in : prev_up;
                    } else {
                        r_up   = shfl_r;
                        r_left = (c == 0) ? left_in : r_curr;
                        r_diag = (c == 0) ? left_up_in : prev_up;
                    }

                    const scalar_t d_ij = wtile[lane * 32 + c];
                    const scalar_t r_val = d_ij + softmin3(r_diag, r_up, r_left, inv_gamma, gamma);

                    if constexpr (SAVE_R) {
                        wtile[lane * 32 + c] = r_val;
                    }
                    prev_up = r_up;
                    r_curr = r_val;

                    if (lane == 31 && ti + 1 < TM) {
                        bot_curr[ti * 32 + c] = r_val;
                    }
                    if (lane == 31 && c == 31 && ti + 1 < TM && tj + 1 < TN) {
                        corner_curr[ti] = r_val;
                    }
                    if (r0 + lane == M - 1 && c0 + c == N - 1) {
                        out[b] = r_val;
                    }
                }
            }

            if (tj + 1 < TN && lane < tile_h) {
                right_buf[ti * 32 + lane] = r_curr;
            }

            // 3. Coalesced row-wise store of R tile (ONLY R is written; D never touches HBM)
            if constexpr (SAVE_R) {
                __syncwarp();
                for (int r = 0; r < tile_h; ++r) {
                    if (lane < tile_w) {
                        Rb[(r0 + r) * N + (c0 + lane)] = wtile[r * 32 + lane];
                    }
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }
}

template <typename scalar_t>
__global__ void soft_dtw_backward_flash_kernel(
    const scalar_t* __restrict__ X,
    const scalar_t* __restrict__ Y,
    const scalar_t* __restrict__ R,
    const scalar_t* __restrict__ grad_out,
    scalar_t* __restrict__ grad_X,
    scalar_t* __restrict__ grad_Y,
    int M, int N, int C, int TM, int TN,
    scalar_t inv_gamma,
    bool has_grad_x, bool has_grad_y) {
    extern __shared__ unsigned char smem_raw[];
    scalar_t* smem = reinterpret_cast<scalar_t*>(smem_raw);

    const int M_pad = TM * 32;
    scalar_t* E_left_buf = smem;
    scalar_t* E_top_buf[2] = { smem + M_pad, smem + 2 * M_pad };
    scalar_t* Q_left_buf = smem + 3 * M_pad;
    scalar_t* Q_top_buf[2] = { smem + 4 * M_pad, smem + 5 * M_pad };
    scalar_t* E_corner[3] = {
        smem + 6 * M_pad,
        smem + 6 * M_pad + TM,
        smem + 6 * M_pad + 2 * TM
    };
    scalar_t* Q_corner[3] = {
        smem + 6 * M_pad + 3 * TM,
        smem + 6 * M_pad + 4 * TM,
        smem + 6 * M_pad + 5 * TM
    };
    // Per-warp scratch: 1024 (D_tile / G_tile) + 1088 (reused for R_tile[1024] OR X_sub[544]+Y_sub[544]) = 2112 scalars
    scalar_t* warp_mem = smem + 6 * M_pad + 6 * TM;

    const int b = blockIdx.x;
    const scalar_t* Xb = X + static_cast<size_t>(b) * M * C;
    const scalar_t* Yb = Y + static_cast<size_t>(b) * N * C;
    const scalar_t* Rb = R + static_cast<size_t>(b) * M * N;
    scalar_t* gXb = has_grad_x ? (grad_X + static_cast<size_t>(b) * M * C) : nullptr;
    scalar_t* gYb = has_grad_y ? (grad_Y + static_cast<size_t>(b) * N * C) : nullptr;
    const scalar_t g_out = grad_out[b];

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    scalar_t* D_tile = warp_mem + warp_id * 2112;  // [32][32], overwritten with G_tile = g_out * E
    scalar_t* bufB   = D_tile + 1024;              // 1088 scalars: R_tile[1024] OR (X_sub[544] + Y_sub[544])
    scalar_t* R_tile = bufB;
    scalar_t* X_sub  = bufB;
    scalar_t* Y_sub  = bufB + 544;

    const int n_tile_passes = TM + TN - 1;
    for (int P = n_tile_passes - 1; P >= 0; --P) {
        scalar_t* E_top_curr  = E_top_buf[P & 1];
        scalar_t* E_top_next1 = E_top_buf[(P + 1) & 1];
        scalar_t* Q_top_curr  = Q_top_buf[P & 1];
        scalar_t* Q_top_next1 = Q_top_buf[(P + 1) & 1];

        scalar_t* E_cor_curr  = E_corner[P % 3];
        scalar_t* E_cor_next2 = E_corner[(P + 2) % 3];
        scalar_t* Q_cor_curr  = Q_corner[P % 3];
        scalar_t* Q_cor_next2 = Q_corner[(P + 2) % 3];

        const int ti_min = max(0, P - (TN - 1));
        const int ti_max = min(TM - 1, P);
        const int n_tiles = ti_max - ti_min + 1;

        for (int idx = warp_id; idx < n_tiles; idx += num_warps) {
            const int ti = ti_min + idx;
            const int tj = P - ti;
            const int r0 = ti * 32;
            const int c0 = tj * 32;
            const int tile_h = min(32, M - r0);
            const int tile_w = min(32, N - c0);

            // 1. Recompute D_tile[32][32] on-chip from X and Y (saves reading/storing B*M*N D!)
            for (int c_base = 0; c_base < C; c_base += 16) {
                const int kc = min(16, C - c_base);
                for (int e = lane; e < tile_h * kc; e += 32) {
                    const int r = e / kc;
                    const int k = e % kc;
                    X_sub[r * 17 + k] = Xb[(r0 + r) * C + (c_base + k)];
                }
                for (int e = lane; e < tile_w * kc; e += 32) {
                    const int c = e / kc;
                    const int k = e % kc;
                    Y_sub[c * 17 + k] = Yb[(c0 + c) * C + (c_base + k)];
                }
                __syncwarp();

                if (lane < tile_h) {
                    scalar_t x_reg[16];
                    for (int k = 0; k < kc; ++k) {
                        x_reg[k] = X_sub[lane * 17 + k];
                    }
                    for (int c = 0; c < tile_w; ++c) {
                        scalar_t acc = (c_base == 0) ? static_cast<scalar_t>(0) : D_tile[lane * 32 + c];
                        for (int k = 0; k < kc; ++k) {
                            const scalar_t diff = x_reg[k] - Y_sub[c * 17 + k];
                            acc += diff * diff;
                        }
                        D_tile[lane * 32 + c] = acc;
                    }
                }
                __syncwarp();
            }

            // 2. Coalesced row-wise load of R_tile[32][32] into bufB
            for (int r = 0; r < tile_h; ++r) {
                if (lane < tile_w) {
                    R_tile[r * 32 + lane] = Rb[(r0 + r) * N + (c0 + lane)];
                }
            }
            __syncwarp();

            // 3. Reverse register-level warp-shuffle wavefront inside 32x32 tile
            const scalar_t e_right_in = (tj + 1 < TN && lane < tile_h)
                                            ? E_left_buf[ti * 32 + lane]
                                            : static_cast<scalar_t>(0);
            const scalar_t q_right_in = (tj + 1 < TN && lane < tile_h)
                                            ? Q_left_buf[ti * 32 + lane]
                                            : static_cast<scalar_t>(0);
            const scalar_t e_right_dn_in = __shfl_down_sync(0xffffffffu, e_right_in, 1);
            const scalar_t q_right_dn_in = __shfl_down_sync(0xffffffffu, q_right_in, 1);

            const scalar_t e_cor_in = (ti + 1 < TM && tj + 1 < TN)
                                          ? E_cor_next2[ti + 1]
                                          : static_cast<scalar_t>(0);
            const scalar_t q_cor_in = (ti + 1 < TM && tj + 1 < TN)
                                          ? Q_cor_next2[ti + 1]
                                          : static_cast<scalar_t>(0);
            const scalar_t* E_bot_ptr = (ti + 1 < TM) ? (E_top_next1 + (ti + 1) * 32) : nullptr;
            const scalar_t* Q_bot_ptr = (ti + 1 < TM) ? (Q_top_next1 + (ti + 1) * 32) : nullptr;

            scalar_t e_curr = static_cast<scalar_t>(0);
            scalar_t q_curr = static_cast<scalar_t>(0);
            scalar_t prev_e_dn = static_cast<scalar_t>(0);
            scalar_t prev_q_dn = static_cast<scalar_t>(0);

            const int n_sub = tile_h + tile_w - 1;
            for (int p = n_sub - 1; p >= 0; --p) {
                const scalar_t shfl_e = __shfl_down_sync(0xffffffffu, e_curr, 1);
                const scalar_t shfl_q = __shfl_down_sync(0xffffffffu, q_curr, 1);
                const int c = p - lane;

                if (lane < tile_h && c >= 0 && c < tile_w) {
                    const int gi = r0 + lane;
                    const int gj = c0 + c;
                    const scalar_t r_cur = R_tile[lane * 32 + c];
                    const scalar_t d_cur = D_tile[lane * 32 + c];

                    scalar_t e_dn = static_cast<scalar_t>(0);
                    scalar_t q_dn = static_cast<scalar_t>(0);
                    if (gi + 1 < M) {
                        if (lane + 1 < tile_h) {
                            e_dn = shfl_e;
                            q_dn = shfl_q;
                        } else {
                            e_dn = E_bot_ptr[c];
                            q_dn = Q_bot_ptr[c];
                        }
                    }

                    scalar_t e_val = static_cast<scalar_t>(0);
                    if (gi == M - 1 && gj == N - 1) {
                        e_val = static_cast<scalar_t>(1);
                    } else {
                        if (gi + 1 < M) {
                            const scalar_t arg = min(static_cast<scalar_t>(0), (q_dn - r_cur) * inv_gamma);
                            e_val += fast_exp(arg) * e_dn;
                        }
                        if (gj + 1 < N) {
                            const scalar_t e_rt = (c + 1 < tile_w) ? e_curr : e_right_in;
                            const scalar_t q_rt = (c + 1 < tile_w) ? q_curr : q_right_in;
                            const scalar_t arg = min(static_cast<scalar_t>(0), (q_rt - r_cur) * inv_gamma);
                            e_val += fast_exp(arg) * e_rt;
                        }
                        if (gi + 1 < M && gj + 1 < N) {
                            scalar_t e_dr, q_dr;
                            if (c + 1 < tile_w) {
                                e_dr = prev_e_dn;
                                q_dr = prev_q_dn;
                            } else if (lane + 1 < tile_h) {
                                e_dr = e_right_dn_in;
                                q_dr = q_right_dn_in;
                            } else {
                                e_dr = e_cor_in;
                                q_dr = q_cor_in;
                            }
                            const scalar_t arg = min(static_cast<scalar_t>(0), (q_dr - r_cur) * inv_gamma);
                            e_val += fast_exp(arg) * e_dr;
                        }
                    }

                    const scalar_t q_val = r_cur - d_cur;
                    D_tile[lane * 32 + c] = g_out * e_val;  // G_tile[r, c]

                    if (lane == 0 && ti > 0) {
                        E_top_curr[ti * 32 + c] = e_val;
                        Q_top_curr[ti * 32 + c] = q_val;
                    }
                    if (lane == 0 && c == 0 && ti > 0 && tj > 0) {
                        E_cor_curr[ti] = e_val;
                        Q_cor_curr[ti] = q_val;
                    }

                    e_curr = e_val;
                    q_curr = q_val;
                    prev_e_dn = e_dn;
                    prev_q_dn = q_dn;
                }
            }

            if (tj > 0 && lane < tile_h) {
                E_left_buf[ti * 32 + lane] = e_curr;
                Q_left_buf[ti * 32 + lane] = q_curr;
            }
            __syncwarp();

            // 4. Fused on-chip contraction of G_tile with (X - Y) -> race-free coalesced store to grad_X, grad_Y
            if (has_grad_x || has_grad_y) {
                for (int c_base = 0; c_base < C; c_base += 16) {
                    const int kc = min(16, C - c_base);
                    for (int e = lane; e < tile_h * kc; e += 32) {
                        const int r = e / kc;
                        const int k = e % kc;
                        X_sub[r * 17 + k] = Xb[(r0 + r) * C + (c_base + k)];
                    }
                    for (int e = lane; e < tile_w * kc; e += 32) {
                        const int c = e / kc;
                        const int k = e % kc;
                        Y_sub[c * 17 + k] = Yb[(c0 + c) * C + (c_base + k)];
                    }
                    __syncwarp();

                    scalar_t dx_acc[16];
                    scalar_t dy_acc[16];
                    for (int k = 0; k < kc; ++k) {
                        dx_acc[k] = static_cast<scalar_t>(0);
                        dy_acc[k] = static_cast<scalar_t>(0);
                    }

                    if (has_grad_x && lane < tile_h) {
                        scalar_t x_reg[16];
                        for (int k = 0; k < kc; ++k) {
                            x_reg[k] = X_sub[lane * 17 + k];
                        }
                        for (int c = 0; c < tile_w; ++c) {
                            const scalar_t g_rc = D_tile[lane * 32 + c];
                            for (int k = 0; k < kc; ++k) {
                                dx_acc[k] += g_rc * (x_reg[k] - Y_sub[c * 17 + k]);
                            }
                        }
                    }

                    if (has_grad_y && lane < tile_w) {
                        scalar_t y_reg[16];
                        for (int k = 0; k < kc; ++k) {
                            y_reg[k] = Y_sub[lane * 17 + k];
                        }
                        for (int r = 0; r < tile_h; ++r) {
                            const scalar_t g_rc = D_tile[r * 32 + lane];
                            for (int k = 0; k < kc; ++k) {
                                dy_acc[k] += g_rc * (y_reg[k] - X_sub[r * 17 + k]);
                            }
                        }
                    }
                    __syncwarp();

                    if (has_grad_x && lane < tile_h) {
                        for (int k = 0; k < kc; ++k) {
                            X_sub[lane * 17 + k] = static_cast<scalar_t>(2) * dx_acc[k];
                        }
                    }
                    if (has_grad_y && lane < tile_w) {
                        for (int k = 0; k < kc; ++k) {
                            Y_sub[lane * 17 + k] = static_cast<scalar_t>(2) * dy_acc[k];
                        }
                    }
                    __syncwarp();

                    if (has_grad_x) {
                        for (int e = lane; e < tile_h * kc; e += 32) {
                            const int r = e / kc;
                            const int k = e % kc;
                            gXb[(r0 + r) * C + (c_base + k)] += X_sub[r * 17 + k];
                        }
                    }
                    if (has_grad_y) {
                        for (int e = lane; e < tile_w * kc; e += 32) {
                            const int c = e / kc;
                            const int k = e % kc;
                            gYb[(c0 + c) * C + (c_base + k)] += Y_sub[c * 17 + k];
                        }
                    }
                    __syncwarp();
                }
            }
        }
        __syncthreads();
    }
}

int choose_threads(int min_dim) {
    int t = 32;
    while (t < min_dim && t < 1024) {
        t <<= 1;
    }
    return std::min(t, 1024);
}

template <typename KernelT>
void configure_dynamic_smem(KernelT kernel, size_t smem_bytes) {
    if (smem_bytes > 48 * 1024) {
        int dev = 0;
        cudaGetDevice(&dev);
        int max_optin = 0;
        cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        TORCH_CHECK(
            smem_bytes <= static_cast<size_t>(max_optin),
            "Requested dynamic shared memory (", smem_bytes,
            " bytes) exceeds GPU opt-in limit (", max_optin, " bytes)."
        );
        cudaError_t err = cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
        TORCH_CHECK(err == cudaSuccess, "cudaFuncSetAttribute failed: ", cudaGetErrorString(err));
    }
}

template <typename scalar_t>
__global__ void soft_dtw_backward_tiled_renorm_kernel(
    const scalar_t* __restrict__ D,
    const scalar_t* __restrict__ R,
    const scalar_t* __restrict__ grad_out,
    scalar_t* __restrict__ grad_D,
    int M, int N, int TM, int TN,
    scalar_t inv_gamma) {
    extern __shared__ unsigned char smem_raw[];
    scalar_t* smem = reinterpret_cast<scalar_t*>(smem_raw);

    const int M_pad = TM * 32;
    scalar_t* E_left_buf = smem;
    scalar_t* E_top_buf[2] = { smem + M_pad, smem + 2 * M_pad };
    scalar_t* Q_left_buf = smem + 3 * M_pad;
    scalar_t* Q_top_buf[2] = { smem + 4 * M_pad, smem + 5 * M_pad };
    scalar_t* E_corner[3] = {
        smem + 6 * M_pad,
        smem + 6 * M_pad + TM,
        smem + 6 * M_pad + 2 * TM
    };
    scalar_t* Q_corner[3] = {
        smem + 6 * M_pad + 3 * TM,
        smem + 6 * M_pad + 4 * TM,
        smem + 6 * M_pad + 5 * TM
    };
    scalar_t* warp_tiles = smem + 6 * M_pad + 6 * TM;

    const int b = blockIdx.x;
    const size_t stride = static_cast<size_t>(M) * N;
    const scalar_t* Db = D + b * stride;
    const scalar_t* Rb = R + b * stride;
    scalar_t* gDb = grad_D + b * stride;
    const scalar_t g_out = grad_out[b];

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    scalar_t* R_tile = warp_tiles + warp_id * 2048;
    scalar_t* D_tile = R_tile + 1024;

    const int n_tile_passes = TM + TN - 1;
    for (int P = n_tile_passes - 1; P >= 0; --P) {
        scalar_t* E_top_curr  = E_top_buf[P & 1];
        scalar_t* E_top_next1 = E_top_buf[(P + 1) & 1];
        scalar_t* Q_top_curr  = Q_top_buf[P & 1];
        scalar_t* Q_top_next1 = Q_top_buf[(P + 1) & 1];

        scalar_t* E_cor_curr  = E_corner[P % 3];
        scalar_t* E_cor_next2 = E_corner[(P + 2) % 3];
        scalar_t* Q_cor_curr  = Q_corner[P % 3];
        scalar_t* Q_cor_next2 = Q_corner[(P + 2) % 3];

        const int ti_min = max(0, P - (TN - 1));
        const int ti_max = min(TM - 1, P);
        const int n_tiles = ti_max - ti_min + 1;

        for (int idx = warp_id; idx < n_tiles; idx += num_warps) {
            const int ti = ti_min + idx;
            const int tj = P - ti;
            const int r0 = ti * 32;
            const int c0 = tj * 32;
            const int tile_h = min(32, M - r0);
            const int tile_w = min(32, N - c0);

            // 1. Coalesced row-wise load of R and D tiles into SMEM
            for (int r = 0; r < tile_h; ++r) {
                if (lane < tile_w) {
                    const int gidx = (r0 + r) * N + (c0 + lane);
                    R_tile[r * 32 + lane] = Rb[gidx];
                    D_tile[r * 32 + lane] = Db[gidx];
                }
            }
            __syncwarp();

            // Load incoming right / bottom / bottom-right borders
            const scalar_t e_right_in = (tj + 1 < TN && lane < tile_h)
                                            ? E_left_buf[ti * 32 + lane]
                                            : static_cast<scalar_t>(0);
            const scalar_t q_right_in = (tj + 1 < TN && lane < tile_h)
                                            ? Q_left_buf[ti * 32 + lane]
                                            : static_cast<scalar_t>(0);
            const scalar_t e_right_dn_in = __shfl_down_sync(0xffffffffu, e_right_in, 1);
            const scalar_t q_right_dn_in = __shfl_down_sync(0xffffffffu, q_right_in, 1);

            const scalar_t e_cor_in = (ti + 1 < TM && tj + 1 < TN)
                                          ? E_cor_next2[ti + 1]
                                          : static_cast<scalar_t>(0);
            const scalar_t q_cor_in = (ti + 1 < TM && tj + 1 < TN)
                                          ? Q_cor_next2[ti + 1]
                                          : static_cast<scalar_t>(0);
            const scalar_t* E_bot_ptr = (ti + 1 < TM) ? (E_top_next1 + (ti + 1) * 32) : nullptr;
            const scalar_t* Q_bot_ptr = (ti + 1 < TM) ? (Q_top_next1 + (ti + 1) * 32) : nullptr;

            // 2. Reverse register-level warp-shuffle wavefront inside 32x32 tile
            scalar_t e_curr = static_cast<scalar_t>(0);
            scalar_t q_curr = static_cast<scalar_t>(0);
            scalar_t prev_e_dn = static_cast<scalar_t>(0);
            scalar_t prev_q_dn = static_cast<scalar_t>(0);

            const int n_sub = tile_h + tile_w - 1;
            for (int p = n_sub - 1; p >= 0; --p) {
                const scalar_t shfl_e = __shfl_down_sync(0xffffffffu, e_curr, 1);
                const scalar_t shfl_q = __shfl_down_sync(0xffffffffu, q_curr, 1);
                const int c = p - lane;

                if (lane < tile_h && c >= 0 && c < tile_w) {
                    const int gi = r0 + lane;
                    const int gj = c0 + c;
                    const scalar_t r_cur = R_tile[lane * 32 + c];
                    const scalar_t d_cur = D_tile[lane * 32 + c];

                    scalar_t e_dn = static_cast<scalar_t>(0);
                    scalar_t q_dn = static_cast<scalar_t>(0);
                    if (gi + 1 < M) {
                        if (lane + 1 < tile_h) {
                            e_dn = shfl_e;
                            q_dn = shfl_q;
                        } else {
                            e_dn = E_bot_ptr[c];
                            q_dn = Q_bot_ptr[c];
                        }
                    }

                    scalar_t e_val = static_cast<scalar_t>(0);
                    if (gi == M - 1 && gj == N - 1) {
                        e_val = static_cast<scalar_t>(1);
                    } else {
                        if (gi + 1 < M) {
                            const scalar_t arg = min(static_cast<scalar_t>(0), (q_dn - r_cur) * inv_gamma);
                            e_val += fast_exp(arg) * e_dn;
                        }
                        if (gj + 1 < N) {
                            const scalar_t e_rt = (c + 1 < tile_w) ? e_curr : e_right_in;
                            const scalar_t q_rt = (c + 1 < tile_w) ? q_curr : q_right_in;
                            const scalar_t arg = min(static_cast<scalar_t>(0), (q_rt - r_cur) * inv_gamma);
                            e_val += fast_exp(arg) * e_rt;
                        }
                        if (gi + 1 < M && gj + 1 < N) {
                            scalar_t e_dr, q_dr;
                            if (c + 1 < tile_w) {
                                e_dr = prev_e_dn;
                                q_dr = prev_q_dn;
                            } else if (lane + 1 < tile_h) {
                                e_dr = e_right_dn_in;
                                q_dr = q_right_dn_in;
                            } else {
                                e_dr = e_cor_in;
                                q_dr = q_cor_in;
                            }
                            const scalar_t arg = min(static_cast<scalar_t>(0), (q_dr - r_cur) * inv_gamma);
                            e_val += fast_exp(arg) * e_dr;
                        }
                    }

                    D_tile[lane * 32 + c] = g_out * e_val;

                    // R is immutable. At tile boundaries load the one-cell halo from R.
                    const scalar_t inf = pos_inf<scalar_t>();
                    const size_t ix = static_cast<size_t>(gi)*N + gj;
                    const scalar_t up = lane ? R_tile[(lane-1)*32+c] : (gi ? Rb[ix-N] : inf);
                    const scalar_t left = c ? R_tile[lane*32+c-1] : (gj ? Rb[ix-1] : inf);
                    const scalar_t diag = (lane && c) ? R_tile[(lane-1)*32+c-1] :
                         ((gi && gj) ? Rb[ix-N-1] : ((!gi && !gj) ? scalar_t(0) : inf));
                    const scalar_t q_val = r_cur - d_cur;

                    const scalar_t wu = fast_exp(min(scalar_t(0),(q_val-up)*inv_gamma));
                    const scalar_t wl = fast_exp(min(scalar_t(0),(q_val-left)*inv_gamma));
                    const scalar_t wd = fast_exp(min(scalar_t(0),(q_val-diag)*inv_gamma));
                    const scalar_t scaled = e_val / ((wu + wl) + wd);

                    e_val = scaled;

                    if (lane == 0 && ti > 0) {
                        E_top_curr[ti * 32 + c] = e_val;
                        Q_top_curr[ti * 32 + c] = q_val;
                    }
                    if (lane == 0 && c == 0 && ti > 0 && tj > 0) {
                        E_cor_curr[ti] = e_val;
                        Q_cor_curr[ti] = q_val;
                    }

                    e_curr = e_val;
                    q_curr = q_val;
                    prev_e_dn = e_dn;
                    prev_q_dn = q_dn;
                }
            }

            // Save leftmost column of this tile for (ti, tj - 1)
            if (tj > 0 && lane < tile_h) {
                E_left_buf[ti * 32 + lane] = e_curr;
                Q_left_buf[ti * 32 + lane] = q_curr;
            }

            // 3. Coalesced row-wise store of grad_D tile back to Global Memory
            __syncwarp();
            for (int r = 0; r < tile_h; ++r) {
                if (lane < tile_w) {
                    gDb[(r0 + r) * N + (c0 + lane)] = D_tile[r * 32 + lane];
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }
}

template <typename scalar_t>
__global__ void soft_dtw_backward_tiled_local_kernel(
    const scalar_t* __restrict__ D,
    const scalar_t* __restrict__ R,
    const scalar_t* __restrict__ grad_out,
    scalar_t* __restrict__ grad_D,
    int M, int N, int TM, int TN,
    scalar_t inv_gamma) {
    extern __shared__ unsigned char smem_raw[];
    scalar_t* smem = reinterpret_cast<scalar_t*>(smem_raw);

    const int M_pad = TM * 32;
    scalar_t* E_left_buf = smem;
    scalar_t* E_top_buf[2] = { smem + M_pad, smem + 2 * M_pad };
    scalar_t* Q_left_buf = smem + 3 * M_pad;
    scalar_t* Q_top_buf[2] = { smem + 4 * M_pad, smem + 5 * M_pad };
    scalar_t* E_corner[3] = {
        smem + 6 * M_pad,
        smem + 6 * M_pad + TM,
        smem + 6 * M_pad + 2 * TM
    };
    scalar_t* Q_corner[3] = {
        smem + 6 * M_pad + 3 * TM,
        smem + 6 * M_pad + 4 * TM,
        smem + 6 * M_pad + 5 * TM
    };
    scalar_t* warp_tiles = smem + 6 * M_pad + 6 * TM;

    const int b = blockIdx.x;
    const size_t stride = static_cast<size_t>(M) * N;
    const scalar_t* Db = D + b * stride;
    const scalar_t* Rb = R + b * stride;
    scalar_t* gDb = grad_D + b * stride;
    const scalar_t g_out = grad_out[b];

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    scalar_t* R_tile = warp_tiles + warp_id * 2048;
    scalar_t* D_tile = R_tile + 1024;

    const int n_tile_passes = TM + TN - 1;
    for (int P = n_tile_passes - 1; P >= 0; --P) {
        scalar_t* E_top_curr  = E_top_buf[P & 1];
        scalar_t* E_top_next1 = E_top_buf[(P + 1) & 1];
        scalar_t* Q_top_curr  = Q_top_buf[P & 1];
        scalar_t* Q_top_next1 = Q_top_buf[(P + 1) & 1];

        scalar_t* E_cor_curr  = E_corner[P % 3];
        scalar_t* E_cor_next2 = E_corner[(P + 2) % 3];
        scalar_t* Q_cor_curr  = Q_corner[P % 3];
        scalar_t* Q_cor_next2 = Q_corner[(P + 2) % 3];

        const int ti_min = max(0, P - (TN - 1));
        const int ti_max = min(TM - 1, P);
        const int n_tiles = ti_max - ti_min + 1;

        for (int idx = warp_id; idx < n_tiles; idx += num_warps) {
            const int ti = ti_min + idx;
            const int tj = P - ti;
            const int r0 = ti * 32;
            const int c0 = tj * 32;
            const int tile_h = min(32, M - r0);
            const int tile_w = min(32, N - c0);

            // 1. Coalesced row-wise load of R and D tiles into SMEM
            for (int r = 0; r < tile_h; ++r) {
                if (lane < tile_w) {
                    const int gidx = (r0 + r) * N + (c0 + lane);
                    R_tile[r * 32 + lane] = Rb[gidx];
                    // D not used in normalized backward.
                }
            }
            __syncwarp();

            // Load incoming right / bottom / bottom-right borders
            const scalar_t e_right_in = (tj + 1 < TN && lane < tile_h)
                                            ? E_left_buf[ti * 32 + lane]
                                            : static_cast<scalar_t>(0);
            const scalar_t q_right_in = (tj + 1 < TN && lane < tile_h)
                                            ? Q_left_buf[ti * 32 + lane]
                                            : static_cast<scalar_t>(0);
            const scalar_t e_right_dn_in = __shfl_down_sync(0xffffffffu, e_right_in, 1);
            const scalar_t q_right_dn_in = __shfl_down_sync(0xffffffffu, q_right_in, 1);

            const scalar_t e_cor_in = (ti + 1 < TM && tj + 1 < TN)
                                          ? E_cor_next2[ti + 1]
                                          : static_cast<scalar_t>(0);
            const scalar_t q_cor_in = (ti + 1 < TM && tj + 1 < TN)
                                          ? Q_cor_next2[ti + 1]
                                          : static_cast<scalar_t>(0);
            const scalar_t* E_bot_ptr = (ti + 1 < TM) ? (E_top_next1 + (ti + 1) * 32) : nullptr;
            const scalar_t* Q_bot_ptr = (ti + 1 < TM) ? (Q_top_next1 + (ti + 1) * 32) : nullptr;

            // 2. Reverse register-level warp-shuffle wavefront inside 32x32 tile
            scalar_t e_curr = static_cast<scalar_t>(0);
            scalar_t q_curr = static_cast<scalar_t>(0);
            scalar_t prev_e_dn = static_cast<scalar_t>(0);
            scalar_t prev_q_dn = static_cast<scalar_t>(0);

            const int n_sub = tile_h + tile_w - 1;
            for (int p = n_sub - 1; p >= 0; --p) {
                const scalar_t shfl_e = __shfl_down_sync(0xffffffffu, e_curr, 1);
                const scalar_t shfl_q = __shfl_down_sync(0xffffffffu, q_curr, 1);
                const int c = p - lane;

                if (lane < tile_h && c >= 0 && c < tile_w) {
                    const int gi = r0 + lane;
                    const int gj = c0 + c;
                    const scalar_t r_cur = R_tile[lane * 32 + c];


                    scalar_t e_dn = static_cast<scalar_t>(0);
                    scalar_t q_dn = static_cast<scalar_t>(0);
                    if (gi + 1 < M) {
                        if (lane + 1 < tile_h) {
                            e_dn = shfl_e;
                            q_dn = shfl_q;
                        } else {
                            e_dn = E_bot_ptr[c];
                            q_dn = Q_bot_ptr[c];
                        }
                    }

                    scalar_t e_val = static_cast<scalar_t>(0);
                    if (gi == M - 1 && gj == N - 1) {
                        e_val = static_cast<scalar_t>(1);
                    } else {
                        if (gi + 1 < M) {
                            const scalar_t arg = min(static_cast<scalar_t>(0), (q_dn - r_cur) * inv_gamma);
                            e_val += fast_exp(arg) * e_dn;
                        }
                        if (gj + 1 < N) {
                            const scalar_t e_rt = (c + 1 < tile_w) ? e_curr : e_right_in;
                            const scalar_t q_rt = (c + 1 < tile_w) ? q_curr : q_right_in;
                            const scalar_t arg = min(static_cast<scalar_t>(0), (q_rt - r_cur) * inv_gamma);
                            e_val += fast_exp(arg) * e_rt;
                        }
                        if (gi + 1 < M && gj + 1 < N) {
                            scalar_t e_dr, q_dr;
                            if (c + 1 < tile_w) {
                                e_dr = prev_e_dn;
                                q_dr = prev_q_dn;
                            } else if (lane + 1 < tile_h) {
                                e_dr = e_right_dn_in;
                                q_dr = q_right_dn_in;
                            } else {
                                e_dr = e_cor_in;
                                q_dr = q_cor_in;
                            }
                            const scalar_t arg = min(static_cast<scalar_t>(0), (q_dr - r_cur) * inv_gamma);
                            e_val += fast_exp(arg) * e_dr;
                        }
                    }

                    D_tile[lane * 32 + c] = g_out * e_val;

                    // R is immutable. At tile boundaries load the one-cell halo from R.
                    const scalar_t inf = pos_inf<scalar_t>();
                    const size_t ix = static_cast<size_t>(gi)*N + gj;
                    const scalar_t up = lane ? R_tile[(lane-1)*32+c] : (gi ? Rb[ix-N] : inf);
                    const scalar_t left = c ? R_tile[lane*32+c-1] : (gj ? Rb[ix-1] : inf);
                    const scalar_t diag = (lane && c) ? R_tile[(lane-1)*32+c-1] :
                         ((gi && gj) ? Rb[ix-N-1] : ((!gi && !gj) ? scalar_t(0) : inf));
                    const scalar_t q_val = min(up,min(left,diag));

                    const scalar_t wu = fast_exp(min(scalar_t(0),(q_val-up)*inv_gamma));
                    const scalar_t wl = fast_exp(min(scalar_t(0),(q_val-left)*inv_gamma));
                    const scalar_t wd = fast_exp(min(scalar_t(0),(q_val-diag)*inv_gamma));
                    const scalar_t scaled = e_val / ((wu + wl) + wd);

                    e_val = scaled;

                    if (lane == 0 && ti > 0) {
                        E_top_curr[ti * 32 + c] = e_val;
                        Q_top_curr[ti * 32 + c] = q_val;
                    }
                    if (lane == 0 && c == 0 && ti > 0 && tj > 0) {
                        E_cor_curr[ti] = e_val;
                        Q_cor_curr[ti] = q_val;
                    }

                    e_curr = e_val;
                    q_curr = q_val;
                    prev_e_dn = e_dn;
                    prev_q_dn = q_dn;
                }
            }

            // Save leftmost column of this tile for (ti, tj - 1)
            if (tj > 0 && lane < tile_h) {
                E_left_buf[ti * 32 + lane] = e_curr;
                Q_left_buf[ti * 32 + lane] = q_curr;
            }

            // 3. Coalesced row-wise store of grad_D tile back to Global Memory
            __syncwarp();
            for (int r = 0; r < tile_h; ++r) {
                if (lane < tile_w) {
                    gDb[(r0 + r) * N + (c0 + lane)] = D_tile[r * 32 + lane];
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }
}

template <typename scalar_t>
__global__ void soft_dtw_backward_tiled_push_kernel(
    const scalar_t* __restrict__ D,
    const scalar_t* __restrict__ R,
    const scalar_t* __restrict__ grad_out,
    scalar_t* __restrict__ grad_D,
    int M, int N, int TM, int TN,
    scalar_t inv_gamma) {
    extern __shared__ unsigned char smem_raw[];
    scalar_t* smem = reinterpret_cast<scalar_t*>(smem_raw);

    const int M_pad = TM * 32;
    scalar_t* E_left_buf = smem;
    scalar_t* E_top_buf[2] = { smem + M_pad, smem + 2 * M_pad };
    scalar_t* Q_left_buf = smem + 3 * M_pad;
    scalar_t* Q_top_buf[2] = { smem + 4 * M_pad, smem + 5 * M_pad };
    scalar_t* E_corner[3] = {
        smem + 6 * M_pad,
        smem + 6 * M_pad + TM,
        smem + 6 * M_pad + 2 * TM
    };
    scalar_t* Q_corner[3] = {
        smem + 6 * M_pad + 3 * TM,
        smem + 6 * M_pad + 4 * TM,
        smem + 6 * M_pad + 5 * TM
    };
    scalar_t* warp_tiles = smem + 6 * M_pad + 6 * TM;

    const int b = blockIdx.x;
    const size_t stride = static_cast<size_t>(M) * N;
    const scalar_t* Db = D + b * stride;
    const scalar_t* Rb = R + b * stride;
    scalar_t* gDb = grad_D + b * stride;
    const scalar_t g_out = grad_out[b];

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    scalar_t* R_tile = warp_tiles + warp_id * 2048;
    scalar_t* D_tile = R_tile + 1024;

    const int n_tile_passes = TM + TN - 1;
    for (int P = n_tile_passes - 1; P >= 0; --P) {
        scalar_t* E_top_curr  = E_top_buf[P & 1];
        scalar_t* E_top_next1 = E_top_buf[(P + 1) & 1];
        scalar_t* Q_top_curr  = Q_top_buf[P & 1];
        scalar_t* Q_top_next1 = Q_top_buf[(P + 1) & 1];

        scalar_t* E_cor_curr  = E_corner[P % 3];
        scalar_t* E_cor_next2 = E_corner[(P + 2) % 3];
        scalar_t* Q_cor_curr  = Q_corner[P % 3];
        scalar_t* Q_cor_next2 = Q_corner[(P + 2) % 3];

        const int ti_min = max(0, P - (TN - 1));
        const int ti_max = min(TM - 1, P);
        const int n_tiles = ti_max - ti_min + 1;

        for (int idx = warp_id; idx < n_tiles; idx += num_warps) {
            const int ti = ti_min + idx;
            const int tj = P - ti;
            const int r0 = ti * 32;
            const int c0 = tj * 32;
            const int tile_h = min(32, M - r0);
            const int tile_w = min(32, N - c0);

            // 1. Coalesced row-wise load of R and D tiles into SMEM
            for (int r = 0; r < tile_h; ++r) {
                if (lane < tile_w) {
                    const int gidx = (r0 + r) * N + (c0 + lane);
                    R_tile[r * 32 + lane] = Rb[gidx];
                    // D not used in normalized backward.
                }
            }
            __syncwarp();

            // Load incoming right / bottom / bottom-right borders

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

                    // R is immutable. At tile boundaries load the one-cell halo from R.
                    const scalar_t inf = pos_inf<scalar_t>();
                    const size_t ix = static_cast<size_t>(gi)*N + gj;
                    const scalar_t up = lane ? R_tile[(lane-1)*32+c] : (gi ? Rb[ix-N] : inf);
                    const scalar_t left = c ? R_tile[lane*32+c-1] : (gj ? Rb[ix-1] : inf);
                    const scalar_t diag = (lane && c) ? R_tile[(lane-1)*32+c-1] :
                         ((gi && gj) ? Rb[ix-N-1] : ((!gi && !gj) ? scalar_t(0) : inf));

                    const scalar_t q_val=min(up,min(left,diag));

                    const scalar_t wu = fast_exp(min(scalar_t(0),(q_val-up)*inv_gamma));
                    const scalar_t wl = fast_exp(min(scalar_t(0),(q_val-left)*inv_gamma));
                    const scalar_t wd = fast_exp(min(scalar_t(0),(q_val-diag)*inv_gamma));
                    const scalar_t scaled = e_val / ((wu + wl) + wd);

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
            __syncwarp();
            for (int r = 0; r < tile_h; ++r) {
                if (lane < tile_w) {
                    gDb[(r0 + r) * N + (c0 + lane)] = D_tile[r * 32 + lane];
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }
}

template <typename scalar_t>
__global__ void soft_dtw_backward_flash_renorm_kernel(
    const scalar_t* __restrict__ X,
    const scalar_t* __restrict__ Y,
    const scalar_t* __restrict__ R,
    const scalar_t* __restrict__ grad_out,
    scalar_t* __restrict__ grad_X,
    scalar_t* __restrict__ grad_Y,
    int M, int N, int C, int TM, int TN,
    scalar_t inv_gamma,
    bool has_grad_x, bool has_grad_y) {
    extern __shared__ unsigned char smem_raw[];
    scalar_t* smem = reinterpret_cast<scalar_t*>(smem_raw);

    const int M_pad = TM * 32;
    scalar_t* E_left_buf = smem;
    scalar_t* E_top_buf[2] = { smem + M_pad, smem + 2 * M_pad };
    scalar_t* Q_left_buf = smem + 3 * M_pad;
    scalar_t* Q_top_buf[2] = { smem + 4 * M_pad, smem + 5 * M_pad };
    scalar_t* E_corner[3] = {
        smem + 6 * M_pad,
        smem + 6 * M_pad + TM,
        smem + 6 * M_pad + 2 * TM
    };
    scalar_t* Q_corner[3] = {
        smem + 6 * M_pad + 3 * TM,
        smem + 6 * M_pad + 4 * TM,
        smem + 6 * M_pad + 5 * TM
    };
    // Per-warp scratch: 1024 (D_tile / G_tile) + 1088 (reused for R_tile[1024] OR X_sub[544]+Y_sub[544]) = 2112 scalars
    scalar_t* warp_mem = smem + 6 * M_pad + 6 * TM;

    const int b = blockIdx.x;
    const scalar_t* Xb = X + static_cast<size_t>(b) * M * C;
    const scalar_t* Yb = Y + static_cast<size_t>(b) * N * C;
    const scalar_t* Rb = R + static_cast<size_t>(b) * M * N;
    scalar_t* gXb = has_grad_x ? (grad_X + static_cast<size_t>(b) * M * C) : nullptr;
    scalar_t* gYb = has_grad_y ? (grad_Y + static_cast<size_t>(b) * N * C) : nullptr;
    const scalar_t g_out = grad_out[b];

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    scalar_t* D_tile = warp_mem + warp_id * 2112;  // [32][32], overwritten with G_tile = g_out * E
    scalar_t* bufB   = D_tile + 1024;              // 1088 scalars: R_tile[1024] OR (X_sub[544] + Y_sub[544])
    scalar_t* R_tile = bufB;
    scalar_t* X_sub  = bufB;
    scalar_t* Y_sub  = bufB + 544;

    const int n_tile_passes = TM + TN - 1;
    for (int P = n_tile_passes - 1; P >= 0; --P) {
        scalar_t* E_top_curr  = E_top_buf[P & 1];
        scalar_t* E_top_next1 = E_top_buf[(P + 1) & 1];
        scalar_t* Q_top_curr  = Q_top_buf[P & 1];
        scalar_t* Q_top_next1 = Q_top_buf[(P + 1) & 1];

        scalar_t* E_cor_curr  = E_corner[P % 3];
        scalar_t* E_cor_next2 = E_corner[(P + 2) % 3];
        scalar_t* Q_cor_curr  = Q_corner[P % 3];
        scalar_t* Q_cor_next2 = Q_corner[(P + 2) % 3];

        const int ti_min = max(0, P - (TN - 1));
        const int ti_max = min(TM - 1, P);
        const int n_tiles = ti_max - ti_min + 1;

        for (int idx = warp_id; idx < n_tiles; idx += num_warps) {
            const int ti = ti_min + idx;
            const int tj = P - ti;
            const int r0 = ti * 32;
            const int c0 = tj * 32;
            const int tile_h = min(32, M - r0);
            const int tile_w = min(32, N - c0);

            // 1. Recompute D_tile[32][32] on-chip from X and Y (saves reading/storing B*M*N D!)
            for (int c_base = 0; c_base < C; c_base += 16) {
                const int kc = min(16, C - c_base);
                for (int e = lane; e < tile_h * kc; e += 32) {
                    const int r = e / kc;
                    const int k = e % kc;
                    X_sub[r * 17 + k] = Xb[(r0 + r) * C + (c_base + k)];
                }
                for (int e = lane; e < tile_w * kc; e += 32) {
                    const int c = e / kc;
                    const int k = e % kc;
                    Y_sub[c * 17 + k] = Yb[(c0 + c) * C + (c_base + k)];
                }
                __syncwarp();

                if (lane < tile_h) {
                    scalar_t x_reg[16];
                    for (int k = 0; k < kc; ++k) {
                        x_reg[k] = X_sub[lane * 17 + k];
                    }
                    for (int c = 0; c < tile_w; ++c) {
                        scalar_t acc = (c_base == 0) ? static_cast<scalar_t>(0) : D_tile[lane * 32 + c];
                        for (int k = 0; k < kc; ++k) {
                            const scalar_t diff = x_reg[k] - Y_sub[c * 17 + k];
                            acc += diff * diff;
                        }
                        D_tile[lane * 32 + c] = acc;
                    }
                }
                __syncwarp();
            }

            // 2. Coalesced row-wise load of R_tile[32][32] into bufB
            for (int r = 0; r < tile_h; ++r) {
                if (lane < tile_w) {
                    R_tile[r * 32 + lane] = Rb[(r0 + r) * N + (c0 + lane)];
                }
            }
            __syncwarp();

            // 3. Reverse register-level warp-shuffle wavefront inside 32x32 tile
            const scalar_t e_right_in = (tj + 1 < TN && lane < tile_h)
                                            ? E_left_buf[ti * 32 + lane]
                                            : static_cast<scalar_t>(0);
            const scalar_t q_right_in = (tj + 1 < TN && lane < tile_h)
                                            ? Q_left_buf[ti * 32 + lane]
                                            : static_cast<scalar_t>(0);
            const scalar_t e_right_dn_in = __shfl_down_sync(0xffffffffu, e_right_in, 1);
            const scalar_t q_right_dn_in = __shfl_down_sync(0xffffffffu, q_right_in, 1);

            const scalar_t e_cor_in = (ti + 1 < TM && tj + 1 < TN)
                                          ? E_cor_next2[ti + 1]
                                          : static_cast<scalar_t>(0);
            const scalar_t q_cor_in = (ti + 1 < TM && tj + 1 < TN)
                                          ? Q_cor_next2[ti + 1]
                                          : static_cast<scalar_t>(0);
            const scalar_t* E_bot_ptr = (ti + 1 < TM) ? (E_top_next1 + (ti + 1) * 32) : nullptr;
            const scalar_t* Q_bot_ptr = (ti + 1 < TM) ? (Q_top_next1 + (ti + 1) * 32) : nullptr;

            scalar_t e_curr = static_cast<scalar_t>(0);
            scalar_t q_curr = static_cast<scalar_t>(0);
            scalar_t prev_e_dn = static_cast<scalar_t>(0);
            scalar_t prev_q_dn = static_cast<scalar_t>(0);

            const int n_sub = tile_h + tile_w - 1;
            for (int p = n_sub - 1; p >= 0; --p) {
                const scalar_t shfl_e = __shfl_down_sync(0xffffffffu, e_curr, 1);
                const scalar_t shfl_q = __shfl_down_sync(0xffffffffu, q_curr, 1);
                const int c = p - lane;

                if (lane < tile_h && c >= 0 && c < tile_w) {
                    const int gi = r0 + lane;
                    const int gj = c0 + c;
                    const scalar_t r_cur = R_tile[lane * 32 + c];
                    const scalar_t d_cur = D_tile[lane * 32 + c];

                    scalar_t e_dn = static_cast<scalar_t>(0);
                    scalar_t q_dn = static_cast<scalar_t>(0);
                    if (gi + 1 < M) {
                        if (lane + 1 < tile_h) {
                            e_dn = shfl_e;
                            q_dn = shfl_q;
                        } else {
                            e_dn = E_bot_ptr[c];
                            q_dn = Q_bot_ptr[c];
                        }
                    }

                    scalar_t e_val = static_cast<scalar_t>(0);
                    if (gi == M - 1 && gj == N - 1) {
                        e_val = static_cast<scalar_t>(1);
                    } else {
                        if (gi + 1 < M) {
                            const scalar_t arg = min(static_cast<scalar_t>(0), (q_dn - r_cur) * inv_gamma);
                            e_val += fast_exp(arg) * e_dn;
                        }
                        if (gj + 1 < N) {
                            const scalar_t e_rt = (c + 1 < tile_w) ? e_curr : e_right_in;
                            const scalar_t q_rt = (c + 1 < tile_w) ? q_curr : q_right_in;
                            const scalar_t arg = min(static_cast<scalar_t>(0), (q_rt - r_cur) * inv_gamma);
                            e_val += fast_exp(arg) * e_rt;
                        }
                        if (gi + 1 < M && gj + 1 < N) {
                            scalar_t e_dr, q_dr;
                            if (c + 1 < tile_w) {
                                e_dr = prev_e_dn;
                                q_dr = prev_q_dn;
                            } else if (lane + 1 < tile_h) {
                                e_dr = e_right_dn_in;
                                q_dr = q_right_dn_in;
                            } else {
                                e_dr = e_cor_in;
                                q_dr = q_cor_in;
                            }
                            const scalar_t arg = min(static_cast<scalar_t>(0), (q_dr - r_cur) * inv_gamma);
                            e_val += fast_exp(arg) * e_dr;
                        }
                    }

                    D_tile[lane * 32 + c] = g_out * e_val;

                    // R is immutable. At tile boundaries load the one-cell halo from R.
                    const scalar_t inf = pos_inf<scalar_t>();
                    const size_t ix = static_cast<size_t>(gi)*N + gj;
                    const scalar_t up = lane ? R_tile[(lane-1)*32+c] : (gi ? Rb[ix-N] : inf);
                    const scalar_t left = c ? R_tile[lane*32+c-1] : (gj ? Rb[ix-1] : inf);
                    const scalar_t diag = (lane && c) ? R_tile[(lane-1)*32+c-1] :
                         ((gi && gj) ? Rb[ix-N-1] : ((!gi && !gj) ? scalar_t(0) : inf));
                    const scalar_t q_val = r_cur - d_cur;

                    const scalar_t wu = fast_exp(min(scalar_t(0),(q_val-up)*inv_gamma));
                    const scalar_t wl = fast_exp(min(scalar_t(0),(q_val-left)*inv_gamma));
                    const scalar_t wd = fast_exp(min(scalar_t(0),(q_val-diag)*inv_gamma));
                    const scalar_t scaled = e_val / ((wu + wl) + wd);

                    e_val = scaled;

                    if (lane == 0 && ti > 0) {
                        E_top_curr[ti * 32 + c] = e_val;
                        Q_top_curr[ti * 32 + c] = q_val;
                    }
                    if (lane == 0 && c == 0 && ti > 0 && tj > 0) {
                        E_cor_curr[ti] = e_val;
                        Q_cor_curr[ti] = q_val;
                    }

                    e_curr = e_val;
                    q_curr = q_val;
                    prev_e_dn = e_dn;
                    prev_q_dn = q_dn;
                }
            }

            if (tj > 0 && lane < tile_h) {
                E_left_buf[ti * 32 + lane] = e_curr;
                Q_left_buf[ti * 32 + lane] = q_curr;
            }
            __syncwarp();

            // 4. Fused on-chip contraction of G_tile with (X - Y) -> race-free coalesced store to grad_X, grad_Y
            if (has_grad_x || has_grad_y) {
                for (int c_base = 0; c_base < C; c_base += 16) {
                    const int kc = min(16, C - c_base);
                    for (int e = lane; e < tile_h * kc; e += 32) {
                        const int r = e / kc;
                        const int k = e % kc;
                        X_sub[r * 17 + k] = Xb[(r0 + r) * C + (c_base + k)];
                    }
                    for (int e = lane; e < tile_w * kc; e += 32) {
                        const int c = e / kc;
                        const int k = e % kc;
                        Y_sub[c * 17 + k] = Yb[(c0 + c) * C + (c_base + k)];
                    }
                    __syncwarp();

                    scalar_t dx_acc[16];
                    scalar_t dy_acc[16];
                    for (int k = 0; k < kc; ++k) {
                        dx_acc[k] = static_cast<scalar_t>(0);
                        dy_acc[k] = static_cast<scalar_t>(0);
                    }

                    if (has_grad_x && lane < tile_h) {
                        scalar_t x_reg[16];
                        for (int k = 0; k < kc; ++k) {
                            x_reg[k] = X_sub[lane * 17 + k];
                        }
                        for (int c = 0; c < tile_w; ++c) {
                            const scalar_t g_rc = D_tile[lane * 32 + c];
                            for (int k = 0; k < kc; ++k) {
                                dx_acc[k] += g_rc * (x_reg[k] - Y_sub[c * 17 + k]);
                            }
                        }
                    }

                    if (has_grad_y && lane < tile_w) {
                        scalar_t y_reg[16];
                        for (int k = 0; k < kc; ++k) {
                            y_reg[k] = Y_sub[lane * 17 + k];
                        }
                        for (int r = 0; r < tile_h; ++r) {
                            const scalar_t g_rc = D_tile[r * 32 + lane];
                            for (int k = 0; k < kc; ++k) {
                                dy_acc[k] += g_rc * (y_reg[k] - X_sub[r * 17 + k]);
                            }
                        }
                    }
                    __syncwarp();

                    if (has_grad_x && lane < tile_h) {
                        for (int k = 0; k < kc; ++k) {
                            X_sub[lane * 17 + k] = static_cast<scalar_t>(2) * dx_acc[k];
                        }
                    }
                    if (has_grad_y && lane < tile_w) {
                        for (int k = 0; k < kc; ++k) {
                            Y_sub[lane * 17 + k] = static_cast<scalar_t>(2) * dy_acc[k];
                        }
                    }
                    __syncwarp();

                    if (has_grad_x) {
                        for (int e = lane; e < tile_h * kc; e += 32) {
                            const int r = e / kc;
                            const int k = e % kc;
                            gXb[(r0 + r) * C + (c_base + k)] += X_sub[r * 17 + k];
                        }
                    }
                    if (has_grad_y) {
                        for (int e = lane; e < tile_w * kc; e += 32) {
                            const int c = e / kc;
                            const int k = e % kc;
                            gYb[(c0 + c) * C + (c_base + k)] += Y_sub[c * 17 + k];
                        }
                    }
                    __syncwarp();
                }
            }
        }
        __syncthreads();
    }
}

template <typename scalar_t>
__global__ void soft_dtw_backward_flash_local_kernel(
    const scalar_t* __restrict__ X,
    const scalar_t* __restrict__ Y,
    const scalar_t* __restrict__ R,
    const scalar_t* __restrict__ grad_out,
    scalar_t* __restrict__ grad_X,
    scalar_t* __restrict__ grad_Y,
    int M, int N, int C, int TM, int TN,
    scalar_t inv_gamma,
    bool has_grad_x, bool has_grad_y) {
    extern __shared__ unsigned char smem_raw[];
    scalar_t* smem = reinterpret_cast<scalar_t*>(smem_raw);

    const int M_pad = TM * 32;
    scalar_t* E_left_buf = smem;
    scalar_t* E_top_buf[2] = { smem + M_pad, smem + 2 * M_pad };
    scalar_t* Q_left_buf = smem + 3 * M_pad;
    scalar_t* Q_top_buf[2] = { smem + 4 * M_pad, smem + 5 * M_pad };
    scalar_t* E_corner[3] = {
        smem + 6 * M_pad,
        smem + 6 * M_pad + TM,
        smem + 6 * M_pad + 2 * TM
    };
    scalar_t* Q_corner[3] = {
        smem + 6 * M_pad + 3 * TM,
        smem + 6 * M_pad + 4 * TM,
        smem + 6 * M_pad + 5 * TM
    };
    // Per-warp scratch: 1024 (D_tile / G_tile) + 1088 (reused for R_tile[1024] OR X_sub[544]+Y_sub[544]) = 2112 scalars
    scalar_t* warp_mem = smem + 6 * M_pad + 6 * TM;

    const int b = blockIdx.x;
    const scalar_t* Xb = X + static_cast<size_t>(b) * M * C;
    const scalar_t* Yb = Y + static_cast<size_t>(b) * N * C;
    const scalar_t* Rb = R + static_cast<size_t>(b) * M * N;
    scalar_t* gXb = has_grad_x ? (grad_X + static_cast<size_t>(b) * M * C) : nullptr;
    scalar_t* gYb = has_grad_y ? (grad_Y + static_cast<size_t>(b) * N * C) : nullptr;
    const scalar_t g_out = grad_out[b];

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    scalar_t* D_tile = warp_mem + warp_id * 2112;  // [32][32], overwritten with G_tile = g_out * E
    scalar_t* bufB   = D_tile + 1024;              // 1088 scalars: R_tile[1024] OR (X_sub[544] + Y_sub[544])
    scalar_t* R_tile = bufB;
    scalar_t* X_sub  = bufB;
    scalar_t* Y_sub  = bufB + 544;

    const int n_tile_passes = TM + TN - 1;
    for (int P = n_tile_passes - 1; P >= 0; --P) {
        scalar_t* E_top_curr  = E_top_buf[P & 1];
        scalar_t* E_top_next1 = E_top_buf[(P + 1) & 1];
        scalar_t* Q_top_curr  = Q_top_buf[P & 1];
        scalar_t* Q_top_next1 = Q_top_buf[(P + 1) & 1];

        scalar_t* E_cor_curr  = E_corner[P % 3];
        scalar_t* E_cor_next2 = E_corner[(P + 2) % 3];
        scalar_t* Q_cor_curr  = Q_corner[P % 3];
        scalar_t* Q_cor_next2 = Q_corner[(P + 2) % 3];

        const int ti_min = max(0, P - (TN - 1));
        const int ti_max = min(TM - 1, P);
        const int n_tiles = ti_max - ti_min + 1;

        for (int idx = warp_id; idx < n_tiles; idx += num_warps) {
            const int ti = ti_min + idx;
            const int tj = P - ti;
            const int r0 = ti * 32;
            const int c0 = tj * 32;
            const int tile_h = min(32, M - r0);
            const int tile_w = min(32, N - c0);

            // 2. Coalesced row-wise load of R_tile[32][32] into bufB
            for (int r = 0; r < tile_h; ++r) {
                if (lane < tile_w) {
                    R_tile[r * 32 + lane] = Rb[(r0 + r) * N + (c0 + lane)];
                }
            }
            __syncwarp();

            // 3. Reverse register-level warp-shuffle wavefront inside 32x32 tile
            const scalar_t e_right_in = (tj + 1 < TN && lane < tile_h)
                                            ? E_left_buf[ti * 32 + lane]
                                            : static_cast<scalar_t>(0);
            const scalar_t q_right_in = (tj + 1 < TN && lane < tile_h)
                                            ? Q_left_buf[ti * 32 + lane]
                                            : static_cast<scalar_t>(0);
            const scalar_t e_right_dn_in = __shfl_down_sync(0xffffffffu, e_right_in, 1);
            const scalar_t q_right_dn_in = __shfl_down_sync(0xffffffffu, q_right_in, 1);

            const scalar_t e_cor_in = (ti + 1 < TM && tj + 1 < TN)
                                          ? E_cor_next2[ti + 1]
                                          : static_cast<scalar_t>(0);
            const scalar_t q_cor_in = (ti + 1 < TM && tj + 1 < TN)
                                          ? Q_cor_next2[ti + 1]
                                          : static_cast<scalar_t>(0);
            const scalar_t* E_bot_ptr = (ti + 1 < TM) ? (E_top_next1 + (ti + 1) * 32) : nullptr;
            const scalar_t* Q_bot_ptr = (ti + 1 < TM) ? (Q_top_next1 + (ti + 1) * 32) : nullptr;

            scalar_t e_curr = static_cast<scalar_t>(0);
            scalar_t q_curr = static_cast<scalar_t>(0);
            scalar_t prev_e_dn = static_cast<scalar_t>(0);
            scalar_t prev_q_dn = static_cast<scalar_t>(0);

            const int n_sub = tile_h + tile_w - 1;
            for (int p = n_sub - 1; p >= 0; --p) {
                const scalar_t shfl_e = __shfl_down_sync(0xffffffffu, e_curr, 1);
                const scalar_t shfl_q = __shfl_down_sync(0xffffffffu, q_curr, 1);
                const int c = p - lane;

                if (lane < tile_h && c >= 0 && c < tile_w) {
                    const int gi = r0 + lane;
                    const int gj = c0 + c;
                    const scalar_t r_cur = R_tile[lane * 32 + c];


                    scalar_t e_dn = static_cast<scalar_t>(0);
                    scalar_t q_dn = static_cast<scalar_t>(0);
                    if (gi + 1 < M) {
                        if (lane + 1 < tile_h) {
                            e_dn = shfl_e;
                            q_dn = shfl_q;
                        } else {
                            e_dn = E_bot_ptr[c];
                            q_dn = Q_bot_ptr[c];
                        }
                    }

                    scalar_t e_val = static_cast<scalar_t>(0);
                    if (gi == M - 1 && gj == N - 1) {
                        e_val = static_cast<scalar_t>(1);
                    } else {
                        if (gi + 1 < M) {
                            const scalar_t arg = min(static_cast<scalar_t>(0), (q_dn - r_cur) * inv_gamma);
                            e_val += fast_exp(arg) * e_dn;
                        }
                        if (gj + 1 < N) {
                            const scalar_t e_rt = (c + 1 < tile_w) ? e_curr : e_right_in;
                            const scalar_t q_rt = (c + 1 < tile_w) ? q_curr : q_right_in;
                            const scalar_t arg = min(static_cast<scalar_t>(0), (q_rt - r_cur) * inv_gamma);
                            e_val += fast_exp(arg) * e_rt;
                        }
                        if (gi + 1 < M && gj + 1 < N) {
                            scalar_t e_dr, q_dr;
                            if (c + 1 < tile_w) {
                                e_dr = prev_e_dn;
                                q_dr = prev_q_dn;
                            } else if (lane + 1 < tile_h) {
                                e_dr = e_right_dn_in;
                                q_dr = q_right_dn_in;
                            } else {
                                e_dr = e_cor_in;
                                q_dr = q_cor_in;
                            }
                            const scalar_t arg = min(static_cast<scalar_t>(0), (q_dr - r_cur) * inv_gamma);
                            e_val += fast_exp(arg) * e_dr;
                        }
                    }

                    D_tile[lane * 32 + c] = g_out * e_val;

                    // R is immutable. At tile boundaries load the one-cell halo from R.
                    const scalar_t inf = pos_inf<scalar_t>();
                    const size_t ix = static_cast<size_t>(gi)*N + gj;
                    const scalar_t up = lane ? R_tile[(lane-1)*32+c] : (gi ? Rb[ix-N] : inf);
                    const scalar_t left = c ? R_tile[lane*32+c-1] : (gj ? Rb[ix-1] : inf);
                    const scalar_t diag = (lane && c) ? R_tile[(lane-1)*32+c-1] :
                         ((gi && gj) ? Rb[ix-N-1] : ((!gi && !gj) ? scalar_t(0) : inf));
                    const scalar_t q_val = min(up,min(left,diag));

                    const scalar_t wu = fast_exp(min(scalar_t(0),(q_val-up)*inv_gamma));
                    const scalar_t wl = fast_exp(min(scalar_t(0),(q_val-left)*inv_gamma));
                    const scalar_t wd = fast_exp(min(scalar_t(0),(q_val-diag)*inv_gamma));
                    const scalar_t scaled = e_val / ((wu + wl) + wd);

                    e_val = scaled;

                    if (lane == 0 && ti > 0) {
                        E_top_curr[ti * 32 + c] = e_val;
                        Q_top_curr[ti * 32 + c] = q_val;
                    }
                    if (lane == 0 && c == 0 && ti > 0 && tj > 0) {
                        E_cor_curr[ti] = e_val;
                        Q_cor_curr[ti] = q_val;
                    }

                    e_curr = e_val;
                    q_curr = q_val;
                    prev_e_dn = e_dn;
                    prev_q_dn = q_dn;
                }
            }

            if (tj > 0 && lane < tile_h) {
                E_left_buf[ti * 32 + lane] = e_curr;
                Q_left_buf[ti * 32 + lane] = q_curr;
            }
            __syncwarp();

            // 4. Fused on-chip contraction of G_tile with (X - Y) -> race-free coalesced store to grad_X, grad_Y
            if (has_grad_x || has_grad_y) {
                for (int c_base = 0; c_base < C; c_base += 16) {
                    const int kc = min(16, C - c_base);
                    for (int e = lane; e < tile_h * kc; e += 32) {
                        const int r = e / kc;
                        const int k = e % kc;
                        X_sub[r * 17 + k] = Xb[(r0 + r) * C + (c_base + k)];
                    }
                    for (int e = lane; e < tile_w * kc; e += 32) {
                        const int c = e / kc;
                        const int k = e % kc;
                        Y_sub[c * 17 + k] = Yb[(c0 + c) * C + (c_base + k)];
                    }
                    __syncwarp();

                    scalar_t dx_acc[16];
                    scalar_t dy_acc[16];
                    for (int k = 0; k < kc; ++k) {
                        dx_acc[k] = static_cast<scalar_t>(0);
                        dy_acc[k] = static_cast<scalar_t>(0);
                    }

                    if (has_grad_x && lane < tile_h) {
                        scalar_t x_reg[16];
                        for (int k = 0; k < kc; ++k) {
                            x_reg[k] = X_sub[lane * 17 + k];
                        }
                        for (int c = 0; c < tile_w; ++c) {
                            const scalar_t g_rc = D_tile[lane * 32 + c];
                            for (int k = 0; k < kc; ++k) {
                                dx_acc[k] += g_rc * (x_reg[k] - Y_sub[c * 17 + k]);
                            }
                        }
                    }

                    if (has_grad_y && lane < tile_w) {
                        scalar_t y_reg[16];
                        for (int k = 0; k < kc; ++k) {
                            y_reg[k] = Y_sub[lane * 17 + k];
                        }
                        for (int r = 0; r < tile_h; ++r) {
                            const scalar_t g_rc = D_tile[r * 32 + lane];
                            for (int k = 0; k < kc; ++k) {
                                dy_acc[k] += g_rc * (y_reg[k] - X_sub[r * 17 + k]);
                            }
                        }
                    }
                    __syncwarp();

                    if (has_grad_x && lane < tile_h) {
                        for (int k = 0; k < kc; ++k) {
                            X_sub[lane * 17 + k] = static_cast<scalar_t>(2) * dx_acc[k];
                        }
                    }
                    if (has_grad_y && lane < tile_w) {
                        for (int k = 0; k < kc; ++k) {
                            Y_sub[lane * 17 + k] = static_cast<scalar_t>(2) * dy_acc[k];
                        }
                    }
                    __syncwarp();

                    if (has_grad_x) {
                        for (int e = lane; e < tile_h * kc; e += 32) {
                            const int r = e / kc;
                            const int k = e % kc;
                            gXb[(r0 + r) * C + (c_base + k)] += X_sub[r * 17 + k];
                        }
                    }
                    if (has_grad_y) {
                        for (int e = lane; e < tile_w * kc; e += 32) {
                            const int c = e / kc;
                            const int k = e % kc;
                            gYb[(c0 + c) * C + (c_base + k)] += Y_sub[c * 17 + k];
                        }
                    }
                    __syncwarp();
                }
            }
        }
        __syncthreads();
    }
}

template <typename scalar_t>
__global__ void soft_dtw_backward_flash_push_kernel(
    const scalar_t* __restrict__ X,
    const scalar_t* __restrict__ Y,
    const scalar_t* __restrict__ R,
    const scalar_t* __restrict__ grad_out,
    scalar_t* __restrict__ grad_X,
    scalar_t* __restrict__ grad_Y,
    int M, int N, int C, int TM, int TN,
    scalar_t inv_gamma,
    bool has_grad_x, bool has_grad_y) {
    extern __shared__ unsigned char smem_raw[];
    scalar_t* smem = reinterpret_cast<scalar_t*>(smem_raw);

    const int M_pad = TM * 32;
    scalar_t* E_left_buf = smem;
    scalar_t* E_top_buf[2] = { smem + M_pad, smem + 2 * M_pad };
    scalar_t* Q_left_buf = smem + 3 * M_pad;
    scalar_t* Q_top_buf[2] = { smem + 4 * M_pad, smem + 5 * M_pad };
    scalar_t* E_corner[3] = {
        smem + 6 * M_pad,
        smem + 6 * M_pad + TM,
        smem + 6 * M_pad + 2 * TM
    };
    scalar_t* Q_corner[3] = {
        smem + 6 * M_pad + 3 * TM,
        smem + 6 * M_pad + 4 * TM,
        smem + 6 * M_pad + 5 * TM
    };
    // Per-warp scratch: 1024 (D_tile / G_tile) + 1088 (reused for R_tile[1024] OR X_sub[544]+Y_sub[544]) = 2112 scalars
    scalar_t* warp_mem = smem + 6 * M_pad + 6 * TM;

    const int b = blockIdx.x;
    const scalar_t* Xb = X + static_cast<size_t>(b) * M * C;
    const scalar_t* Yb = Y + static_cast<size_t>(b) * N * C;
    const scalar_t* Rb = R + static_cast<size_t>(b) * M * N;
    scalar_t* gXb = has_grad_x ? (grad_X + static_cast<size_t>(b) * M * C) : nullptr;
    scalar_t* gYb = has_grad_y ? (grad_Y + static_cast<size_t>(b) * N * C) : nullptr;
    const scalar_t g_out = grad_out[b];

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    scalar_t* D_tile = warp_mem + warp_id * 2112;  // [32][32], overwritten with G_tile = g_out * E
    scalar_t* bufB   = D_tile + 1024;              // 1088 scalars: R_tile[1024] OR (X_sub[544] + Y_sub[544])
    scalar_t* R_tile = bufB;
    scalar_t* X_sub  = bufB;
    scalar_t* Y_sub  = bufB + 544;

    const int n_tile_passes = TM + TN - 1;
    for (int P = n_tile_passes - 1; P >= 0; --P) {
        scalar_t* E_top_curr  = E_top_buf[P & 1];
        scalar_t* E_top_next1 = E_top_buf[(P + 1) & 1];
        scalar_t* Q_top_curr  = Q_top_buf[P & 1];
        scalar_t* Q_top_next1 = Q_top_buf[(P + 1) & 1];

        scalar_t* E_cor_curr  = E_corner[P % 3];
        scalar_t* E_cor_next2 = E_corner[(P + 2) % 3];
        scalar_t* Q_cor_curr  = Q_corner[P % 3];
        scalar_t* Q_cor_next2 = Q_corner[(P + 2) % 3];

        const int ti_min = max(0, P - (TN - 1));
        const int ti_max = min(TM - 1, P);
        const int n_tiles = ti_max - ti_min + 1;

        for (int idx = warp_id; idx < n_tiles; idx += num_warps) {
            const int ti = ti_min + idx;
            const int tj = P - ti;
            const int r0 = ti * 32;
            const int c0 = tj * 32;
            const int tile_h = min(32, M - r0);
            const int tile_w = min(32, N - c0);

            // 2. Coalesced row-wise load of R_tile[32][32] into bufB
            for (int r = 0; r < tile_h; ++r) {
                if (lane < tile_w) {
                    R_tile[r * 32 + lane] = Rb[(r0 + r) * N + (c0 + lane)];
                }
            }
            __syncwarp();

            // 3. Reverse register-level warp-shuffle wavefront inside 32x32 tile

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

                    // R is immutable. At tile boundaries load the one-cell halo from R.
                    const scalar_t inf = pos_inf<scalar_t>();
                    const size_t ix = static_cast<size_t>(gi)*N + gj;
                    const scalar_t up = lane ? R_tile[(lane-1)*32+c] : (gi ? Rb[ix-N] : inf);
                    const scalar_t left = c ? R_tile[lane*32+c-1] : (gj ? Rb[ix-1] : inf);
                    const scalar_t diag = (lane && c) ? R_tile[(lane-1)*32+c-1] :
                         ((gi && gj) ? Rb[ix-N-1] : ((!gi && !gj) ? scalar_t(0) : inf));

                    const scalar_t q_val=min(up,min(left,diag));

                    const scalar_t wu = fast_exp(min(scalar_t(0),(q_val-up)*inv_gamma));
                    const scalar_t wl = fast_exp(min(scalar_t(0),(q_val-left)*inv_gamma));
                    const scalar_t wd = fast_exp(min(scalar_t(0),(q_val-diag)*inv_gamma));
                    const scalar_t scaled = e_val / ((wu + wl) + wd);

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
            __syncwarp();

            // 4. Fused on-chip contraction of G_tile with (X - Y) -> race-free coalesced store to grad_X, grad_Y
            if (has_grad_x || has_grad_y) {
                for (int c_base = 0; c_base < C; c_base += 16) {
                    const int kc = min(16, C - c_base);
                    for (int e = lane; e < tile_h * kc; e += 32) {
                        const int r = e / kc;
                        const int k = e % kc;
                        X_sub[r * 17 + k] = Xb[(r0 + r) * C + (c_base + k)];
                    }
                    for (int e = lane; e < tile_w * kc; e += 32) {
                        const int c = e / kc;
                        const int k = e % kc;
                        Y_sub[c * 17 + k] = Yb[(c0 + c) * C + (c_base + k)];
                    }
                    __syncwarp();

                    scalar_t dx_acc[16];
                    scalar_t dy_acc[16];
                    for (int k = 0; k < kc; ++k) {
                        dx_acc[k] = static_cast<scalar_t>(0);
                        dy_acc[k] = static_cast<scalar_t>(0);
                    }

                    if (has_grad_x && lane < tile_h) {
                        scalar_t x_reg[16];
                        for (int k = 0; k < kc; ++k) {
                            x_reg[k] = X_sub[lane * 17 + k];
                        }
                        for (int c = 0; c < tile_w; ++c) {
                            const scalar_t g_rc = D_tile[lane * 32 + c];
                            for (int k = 0; k < kc; ++k) {
                                dx_acc[k] += g_rc * (x_reg[k] - Y_sub[c * 17 + k]);
                            }
                        }
                    }

                    if (has_grad_y && lane < tile_w) {
                        scalar_t y_reg[16];
                        for (int k = 0; k < kc; ++k) {
                            y_reg[k] = Y_sub[lane * 17 + k];
                        }
                        for (int r = 0; r < tile_h; ++r) {
                            const scalar_t g_rc = D_tile[r * 32 + lane];
                            for (int k = 0; k < kc; ++k) {
                                dy_acc[k] += g_rc * (y_reg[k] - X_sub[r * 17 + k]);
                            }
                        }
                    }
                    __syncwarp();

                    if (has_grad_x && lane < tile_h) {
                        for (int k = 0; k < kc; ++k) {
                            X_sub[lane * 17 + k] = static_cast<scalar_t>(2) * dx_acc[k];
                        }
                    }
                    if (has_grad_y && lane < tile_w) {
                        for (int k = 0; k < kc; ++k) {
                            Y_sub[lane * 17 + k] = static_cast<scalar_t>(2) * dy_acc[k];
                        }
                    }
                    __syncwarp();

                    if (has_grad_x) {
                        for (int e = lane; e < tile_h * kc; e += 32) {
                            const int r = e / kc;
                            const int k = e % kc;
                            gXb[(r0 + r) * C + (c_base + k)] += X_sub[r * 17 + k];
                        }
                    }
                    if (has_grad_y) {
                        for (int e = lane; e < tile_w * kc; e += 32) {
                            const int c = e / kc;
                            const int k = e % kc;
                            gYb[(c0 + c) * C + (c_base + k)] += Y_sub[c * 17 + k];
                        }
                    }
                    __syncwarp();
                }
            }
        }
        __syncthreads();
    }
}
}  // namespace

// ============================================================================
// C++ / PyTorch Dispatch Wrappers
// ============================================================================

std::vector<torch::Tensor> soft_dtw_forward_global(torch::Tensor D, double gamma) {
    TORCH_CHECK(D.is_cuda(), "D must be a CUDA tensor");
    TORCH_CHECK(D.dim() == 3, "D must have shape [B, M, N]");
    TORCH_CHECK(gamma > 0.0, "gamma must be positive");
    D = D.contiguous();

    const int B = D.size(0);
    const int M = D.size(1);
    const int N = D.size(2);

    auto R = torch::empty_like(D);
    auto out = torch::empty({B}, D.options());

    const int threads = choose_threads(std::min(M, N));
    const auto stream = c10::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES(D.scalar_type(), "soft_dtw_forward_global", [&] {
        const scalar_t g = static_cast<scalar_t>(gamma);
        const scalar_t inv_g = static_cast<scalar_t>(1.0 / gamma);
        soft_dtw_forward_global_kernel<scalar_t><<<B, threads, 0, stream>>>(
            D.data_ptr<scalar_t>(),
            R.data_ptr<scalar_t>(),
            out.data_ptr<scalar_t>(),
            M, N, g, inv_g);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, R};
}

torch::Tensor soft_dtw_backward_global(
    torch::Tensor D, torch::Tensor R, torch::Tensor grad_out, double gamma) {
    TORCH_CHECK(D.is_cuda() && R.is_cuda() && grad_out.is_cuda(), "Inputs must be CUDA tensors");
    D = D.contiguous();
    R = R.contiguous();
    grad_out = grad_out.contiguous();

    const int B = D.size(0);
    const int M = D.size(1);
    const int N = D.size(2);

    auto E = torch::empty_like(D);
    auto grad_D = torch::empty_like(D);

    const int threads = choose_threads(std::min(M, N));
    const auto stream = c10::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES(D.scalar_type(), "soft_dtw_backward_global", [&] {
        const scalar_t inv_g = static_cast<scalar_t>(1.0 / gamma);
        soft_dtw_backward_global_kernel<scalar_t><<<B, threads, 0, stream>>>(
            D.data_ptr<scalar_t>(),
            R.data_ptr<scalar_t>(),
            grad_out.data_ptr<scalar_t>(),
            E.data_ptr<scalar_t>(),
            grad_D.data_ptr<scalar_t>(),
            M, N, inv_g);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return grad_D;
}

std::vector<torch::Tensor> soft_dtw_forward_shared(
    torch::Tensor D, double gamma, bool save_R) {
    TORCH_CHECK(D.is_cuda(), "D must be a CUDA tensor");
    TORCH_CHECK(D.dim() == 3, "D must have shape [B, M, N]");
    TORCH_CHECK(D.size(1) <= D.size(2), "Shared kernel expects M <= N (transpose D if M > N)");
    TORCH_CHECK(gamma > 0.0, "gamma must be positive");
    D = D.contiguous();

    const int B = D.size(0);
    const int M = D.size(1);
    const int N = D.size(2);

    auto out = torch::empty({B}, D.options());
    auto R = save_R ? torch::empty_like(D) : torch::empty({0}, D.options());

    const int threads = choose_threads(M);
    const auto stream = c10::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES(D.scalar_type(), "soft_dtw_forward_shared", [&] {
        const scalar_t g = static_cast<scalar_t>(gamma);
        const scalar_t inv_g = static_cast<scalar_t>(1.0 / gamma);
        const size_t smem_bytes = static_cast<size_t>(3) * M * sizeof(scalar_t);

        if (save_R) {
            auto kernel = soft_dtw_forward_shared_kernel<scalar_t, true>;
            configure_dynamic_smem(kernel, smem_bytes);
            kernel<<<B, threads, smem_bytes, stream>>>(
                D.data_ptr<scalar_t>(),
                R.data_ptr<scalar_t>(),
                out.data_ptr<scalar_t>(),
                M, N, g, inv_g);
        } else {
            auto kernel = soft_dtw_forward_shared_kernel<scalar_t, false>;
            configure_dynamic_smem(kernel, smem_bytes);
            kernel<<<B, threads, smem_bytes, stream>>>(
                D.data_ptr<scalar_t>(),
                nullptr,
                out.data_ptr<scalar_t>(),
                M, N, g, inv_g);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, R};
}

torch::Tensor soft_dtw_backward_shared(
    torch::Tensor D, torch::Tensor R, torch::Tensor grad_out, double gamma) {
    TORCH_CHECK(D.is_cuda() && R.is_cuda() && grad_out.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(D.size(1) <= D.size(2), "Shared kernel expects M <= N (transpose D if M > N)");
    D = D.contiguous();
    R = R.contiguous();
    grad_out = grad_out.contiguous();

    const int B = D.size(0);
    const int M = D.size(1);
    const int N = D.size(2);

    auto grad_D = torch::empty_like(D);
    const int threads = choose_threads(M);
    const auto stream = c10::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES(D.scalar_type(), "soft_dtw_backward_shared", [&] {
        const scalar_t inv_g = static_cast<scalar_t>(1.0 / gamma);
        const size_t smem_bytes = static_cast<size_t>(6) * M * sizeof(scalar_t);
        auto kernel = soft_dtw_backward_shared_kernel<scalar_t>;
        configure_dynamic_smem(kernel, smem_bytes);
        kernel<<<B, threads, smem_bytes, stream>>>(
            D.data_ptr<scalar_t>(),
            R.data_ptr<scalar_t>(),
            grad_out.data_ptr<scalar_t>(),
            grad_D.data_ptr<scalar_t>(),
            M, N, inv_g);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return grad_D;
}

torch::Tensor soft_dtw_forward_fused(
    torch::Tensor X, torch::Tensor Y, double gamma) {
    TORCH_CHECK(X.is_cuda() && Y.is_cuda(), "X and Y must be CUDA tensors");
    TORCH_CHECK(X.dim() == 3 && Y.dim() == 3, "X and Y must have shape [B, M/N, C]");
    TORCH_CHECK(X.size(0) == Y.size(0) && X.size(2) == Y.size(2), "Batch and feature dims must match");
    TORCH_CHECK(X.size(1) <= Y.size(1), "Fused kernel expects M <= N (swap X, Y if M > N)");
    TORCH_CHECK(gamma > 0.0, "gamma must be positive");
    X = X.contiguous();
    Y = Y.contiguous();

    const int B = X.size(0);
    const int M = X.size(1);
    const int N = Y.size(1);
    const int C = X.size(2);

    auto out = torch::empty({B}, X.options());
    const int threads = choose_threads(M);
    const auto stream = c10::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES(X.scalar_type(), "soft_dtw_forward_fused", [&] {
        const scalar_t g = static_cast<scalar_t>(gamma);
        const scalar_t inv_g = static_cast<scalar_t>(1.0 / gamma);
        const size_t dp_bytes = static_cast<size_t>(3) * M * sizeof(scalar_t);
        const size_t xy_bytes = static_cast<size_t>(M + N) * C * sizeof(scalar_t);

        // Cache X and Y in shared memory if total fits comfortably within default 48 KB
        // (preserving higher SM occupancy on RTX 3090).
        if (dp_bytes + xy_bytes <= 48 * 1024) {
            auto kernel = soft_dtw_forward_fused_kernel<scalar_t, true>;
            kernel<<<B, threads, dp_bytes + xy_bytes, stream>>>(
                X.data_ptr<scalar_t>(),
                Y.data_ptr<scalar_t>(),
                out.data_ptr<scalar_t>(),
                M, N, C, g, inv_g);
        } else {
            auto kernel = soft_dtw_forward_fused_kernel<scalar_t, false>;
            configure_dynamic_smem(kernel, dp_bytes);
            kernel<<<B, threads, dp_bytes, stream>>>(
                X.data_ptr<scalar_t>(),
                Y.data_ptr<scalar_t>(),
                out.data_ptr<scalar_t>(),
                M, N, C, g, inv_g);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

int choose_tiled_warps(int TM, size_t border_bytes, size_t warp_bytes) {
    int dev = 0;
    cudaGetDevice(&dev);
    int max_optin = 48 * 1024;
    cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    const size_t safe_optin = (max_optin > 1024) ? static_cast<size_t>(max_optin - 1024) : static_cast<size_t>(max_optin);

    const int max_w = std::min(TM, 8);
    // Prefer fitting in default 48 KB SMEM to allow 2 resident blocks/SM on Ampere
    if (border_bytes + static_cast<size_t>(max_w) * warp_bytes <= 48 * 1024) {
        return max_w;
    }
    if (max_w >= 4 && border_bytes + 4 * warp_bytes <= 48 * 1024) {
        return 4;
    }
    TORCH_CHECK(
        border_bytes + warp_bytes <= safe_optin,
        "Sequence length too large for tiled shared memory (needs ",
        border_bytes + warp_bytes, " bytes, GPU limit ", safe_optin, " bytes)."
    );
    int fit = static_cast<int>((safe_optin - border_bytes) / warp_bytes);
    return std::max(1, std::min(max_w, fit));
}

std::vector<torch::Tensor> soft_dtw_forward_tiled(
    torch::Tensor D, double gamma, bool save_R) {
    TORCH_CHECK(D.is_cuda(), "D must be a CUDA tensor");
    TORCH_CHECK(D.dim() == 3, "D must have shape [B, M, N]");
    TORCH_CHECK(D.size(1) <= D.size(2), "Tiled kernel expects M <= N (transpose D if M > N)");
    TORCH_CHECK(gamma > 0.0, "gamma must be positive");
    D = D.contiguous();

    const int B = D.size(0);
    const int M = D.size(1);
    const int N = D.size(2);
    const int TM = (M + 31) / 32;
    const int TN = (N + 31) / 32;
    const int M_pad = TM * 32;

    auto out = torch::empty({B}, D.options());
    auto R = save_R ? torch::empty_like(D) : torch::empty({0}, D.options());
    const auto stream = c10::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES(D.scalar_type(), "soft_dtw_forward_tiled", [&] {
        const scalar_t g = static_cast<scalar_t>(gamma);
        const scalar_t inv_g = static_cast<scalar_t>(1.0 / gamma);
        const size_t border_bytes = static_cast<size_t>(3 * M_pad + 3 * TM) * sizeof(scalar_t);
        const size_t warp_bytes = static_cast<size_t>(1024) * sizeof(scalar_t);
        const int num_warps = choose_tiled_warps(TM, border_bytes, warp_bytes);
        const size_t smem_bytes = border_bytes + static_cast<size_t>(num_warps) * warp_bytes;

        if (save_R) {
            auto kernel = soft_dtw_forward_tiled_kernel<scalar_t, true>;
            configure_dynamic_smem(kernel, smem_bytes);
            kernel<<<B, num_warps * 32, smem_bytes, stream>>>(
                D.data_ptr<scalar_t>(),
                R.data_ptr<scalar_t>(),
                out.data_ptr<scalar_t>(),
                M, N, TM, TN, g, inv_g);
        } else {
            auto kernel = soft_dtw_forward_tiled_kernel<scalar_t, false>;
            configure_dynamic_smem(kernel, smem_bytes);
            kernel<<<B, num_warps * 32, smem_bytes, stream>>>(
                D.data_ptr<scalar_t>(),
                nullptr,
                out.data_ptr<scalar_t>(),
                M, N, TM, TN, g, inv_g);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, R};
}

torch::Tensor soft_dtw_backward_tiled(
    torch::Tensor D, torch::Tensor R, torch::Tensor grad_out, double gamma) {
    TORCH_CHECK(D.is_cuda() && R.is_cuda() && grad_out.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(D.size(1) <= D.size(2), "Tiled kernel expects M <= N (transpose D if M > N)");
    D = D.contiguous();
    R = R.contiguous();
    grad_out = grad_out.contiguous();

    const int B = D.size(0);
    const int M = D.size(1);
    const int N = D.size(2);
    const int TM = (M + 31) / 32;
    const int TN = (N + 31) / 32;
    const int M_pad = TM * 32;

    auto grad_D = torch::empty_like(D);
    const auto stream = c10::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES(D.scalar_type(), "soft_dtw_backward_tiled", [&] {
        const scalar_t inv_g = static_cast<scalar_t>(1.0 / gamma);
        const size_t border_bytes = static_cast<size_t>(6 * M_pad + 6 * TM) * sizeof(scalar_t);
        const size_t warp_bytes = static_cast<size_t>(2048) * sizeof(scalar_t);
        const int num_warps = choose_tiled_warps(TM, border_bytes, warp_bytes);
        const size_t smem_bytes = border_bytes + static_cast<size_t>(num_warps) * warp_bytes;

        auto kernel = soft_dtw_backward_tiled_kernel<scalar_t>;
        configure_dynamic_smem(kernel, smem_bytes);
        kernel<<<B, num_warps * 32, smem_bytes, stream>>>(
            D.data_ptr<scalar_t>(),
            R.data_ptr<scalar_t>(),
            grad_out.data_ptr<scalar_t>(),
            grad_D.data_ptr<scalar_t>(),
            M, N, TM, TN, inv_g);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return grad_D;
}

std::vector<torch::Tensor> soft_dtw_forward_flash(
    torch::Tensor X, torch::Tensor Y, double gamma, bool save_R) {
    TORCH_CHECK(X.is_cuda() && Y.is_cuda(), "X and Y must be CUDA tensors");
    TORCH_CHECK(X.dim() == 3 && Y.dim() == 3, "X and Y must have shape [B, M/N, C]");
    TORCH_CHECK(X.size(0) == Y.size(0) && X.size(2) == Y.size(2), "Batch and feature dims must match");
    TORCH_CHECK(X.size(1) <= Y.size(1), "Flash kernel expects M <= N (swap X, Y if M > N)");
    TORCH_CHECK(gamma > 0.0, "gamma must be positive");
    X = X.contiguous();
    Y = Y.contiguous();

    const int B = X.size(0);
    const int M = X.size(1);
    const int N = Y.size(1);
    const int C = X.size(2);
    const int TM = (M + 31) / 32;
    const int TN = (N + 31) / 32;
    const int M_pad = TM * 32;

    auto out = torch::empty({B}, X.options());
    auto R = save_R ? torch::empty({B, M, N}, X.options()) : torch::empty({0}, X.options());
    const auto stream = c10::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES(X.scalar_type(), "soft_dtw_forward_flash", [&] {
        const scalar_t g = static_cast<scalar_t>(gamma);
        const scalar_t inv_g = static_cast<scalar_t>(1.0 / gamma);
        const size_t border_bytes = static_cast<size_t>(3 * M_pad + 3 * TM) * sizeof(scalar_t);
        const size_t warp_bytes = static_cast<size_t>(1568) * sizeof(scalar_t);
        const int num_warps = choose_tiled_warps(TM, border_bytes, warp_bytes);
        const size_t smem_bytes = border_bytes + static_cast<size_t>(num_warps) * warp_bytes;

        if (save_R) {
            auto kernel = soft_dtw_forward_flash_kernel<scalar_t, true>;
            configure_dynamic_smem(kernel, smem_bytes);
            kernel<<<B, num_warps * 32, smem_bytes, stream>>>(
                X.data_ptr<scalar_t>(),
                Y.data_ptr<scalar_t>(),
                R.data_ptr<scalar_t>(),
                out.data_ptr<scalar_t>(),
                M, N, C, TM, TN, g, inv_g);
        } else {
            auto kernel = soft_dtw_forward_flash_kernel<scalar_t, false>;
            configure_dynamic_smem(kernel, smem_bytes);
            kernel<<<B, num_warps * 32, smem_bytes, stream>>>(
                X.data_ptr<scalar_t>(),
                Y.data_ptr<scalar_t>(),
                nullptr,
                out.data_ptr<scalar_t>(),
                M, N, C, TM, TN, g, inv_g);
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, R};
}

std::vector<torch::Tensor> soft_dtw_backward_flash(
    torch::Tensor X, torch::Tensor Y, torch::Tensor R, torch::Tensor grad_out,
    double gamma, bool need_grad_x, bool need_grad_y) {
    TORCH_CHECK(X.is_cuda() && Y.is_cuda() && R.is_cuda() && grad_out.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(X.size(1) <= Y.size(1), "Flash kernel expects M <= N (swap X, Y if M > N)");
    X = X.contiguous();
    Y = Y.contiguous();
    R = R.contiguous();
    grad_out = grad_out.contiguous();

    const int B = X.size(0);
    const int M = X.size(1);
    const int N = Y.size(1);
    const int C = X.size(2);
    const int TM = (M + 31) / 32;
    const int TN = (N + 31) / 32;
    const int M_pad = TM * 32;

    auto grad_X = need_grad_x ? torch::zeros_like(X) : torch::empty({0}, X.options());
    auto grad_Y = need_grad_y ? torch::zeros_like(Y) : torch::empty({0}, Y.options());
    const auto stream = c10::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES(X.scalar_type(), "soft_dtw_backward_flash", [&] {
        const scalar_t inv_g = static_cast<scalar_t>(1.0 / gamma);
        const size_t border_bytes = static_cast<size_t>(6 * M_pad + 6 * TM) * sizeof(scalar_t);
        const size_t warp_bytes = static_cast<size_t>(2112) * sizeof(scalar_t);
        const int num_warps = choose_tiled_warps(TM, border_bytes, warp_bytes);
        const size_t smem_bytes = border_bytes + static_cast<size_t>(num_warps) * warp_bytes;

        auto kernel = soft_dtw_backward_flash_kernel<scalar_t>;
        configure_dynamic_smem(kernel, smem_bytes);
        kernel<<<B, num_warps * 32, smem_bytes, stream>>>(
            X.data_ptr<scalar_t>(),
            Y.data_ptr<scalar_t>(),
            R.data_ptr<scalar_t>(),
            grad_out.data_ptr<scalar_t>(),
            need_grad_x ? grad_X.data_ptr<scalar_t>() : nullptr,
            need_grad_y ? grad_Y.data_ptr<scalar_t>() : nullptr,
            M, N, C, TM, TN, inv_g, need_grad_x, need_grad_y);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {grad_X, grad_Y};
}

torch::Tensor soft_dtw_backward_tiled_renorm(
    torch::Tensor D, torch::Tensor R, torch::Tensor grad_out, double gamma) {
    TORCH_CHECK(D.is_cuda() && R.is_cuda() && grad_out.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(D.size(1) <= D.size(2), "Tiled kernel expects M <= N (transpose D if M > N)");
    D = D.contiguous();
    R = R.contiguous();
    grad_out = grad_out.contiguous();

    const int B = D.size(0);
    const int M = D.size(1);
    const int N = D.size(2);
    const int TM = (M + 31) / 32;
    const int TN = (N + 31) / 32;
    const int M_pad = TM * 32;

    auto grad_D = torch::empty_like(D);
    const auto stream = c10::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES(D.scalar_type(), "soft_dtw_backward_tiled_renorm", [&] {
        const scalar_t inv_g = static_cast<scalar_t>(1.0 / gamma);
        const size_t border_bytes = static_cast<size_t>(6 * M_pad + 6 * TM) * sizeof(scalar_t);
        const size_t warp_bytes = static_cast<size_t>(2048) * sizeof(scalar_t);
        const int num_warps = choose_tiled_warps(TM, border_bytes, warp_bytes);
        const size_t smem_bytes = border_bytes + static_cast<size_t>(num_warps) * warp_bytes;

        auto kernel = soft_dtw_backward_tiled_renorm_kernel<scalar_t>;
        configure_dynamic_smem(kernel, smem_bytes);
        kernel<<<B, num_warps * 32, smem_bytes, stream>>>(
            D.data_ptr<scalar_t>(),
            R.data_ptr<scalar_t>(),
            grad_out.data_ptr<scalar_t>(),
            grad_D.data_ptr<scalar_t>(),
            M, N, TM, TN, inv_g);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return grad_D;
}

torch::Tensor soft_dtw_backward_tiled_local(
    torch::Tensor D, torch::Tensor R, torch::Tensor grad_out, double gamma) {
    TORCH_CHECK(D.is_cuda() && R.is_cuda() && grad_out.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(D.size(1) <= D.size(2), "Tiled kernel expects M <= N (transpose D if M > N)");
    D = D.contiguous();
    R = R.contiguous();
    grad_out = grad_out.contiguous();

    const int B = D.size(0);
    const int M = D.size(1);
    const int N = D.size(2);
    const int TM = (M + 31) / 32;
    const int TN = (N + 31) / 32;
    const int M_pad = TM * 32;

    auto grad_D = torch::empty_like(D);
    const auto stream = c10::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES(D.scalar_type(), "soft_dtw_backward_tiled_local", [&] {
        const scalar_t inv_g = static_cast<scalar_t>(1.0 / gamma);
        const size_t border_bytes = static_cast<size_t>(6 * M_pad + 6 * TM) * sizeof(scalar_t);
        const size_t warp_bytes = static_cast<size_t>(2048) * sizeof(scalar_t);
        const int num_warps = choose_tiled_warps(TM, border_bytes, warp_bytes);
        const size_t smem_bytes = border_bytes + static_cast<size_t>(num_warps) * warp_bytes;

        auto kernel = soft_dtw_backward_tiled_local_kernel<scalar_t>;
        configure_dynamic_smem(kernel, smem_bytes);
        kernel<<<B, num_warps * 32, smem_bytes, stream>>>(
            D.data_ptr<scalar_t>(),
            R.data_ptr<scalar_t>(),
            grad_out.data_ptr<scalar_t>(),
            grad_D.data_ptr<scalar_t>(),
            M, N, TM, TN, inv_g);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return grad_D;
}

torch::Tensor soft_dtw_backward_tiled_push(
    torch::Tensor D, torch::Tensor R, torch::Tensor grad_out, double gamma) {
    TORCH_CHECK(D.is_cuda() && R.is_cuda() && grad_out.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(D.size(1) <= D.size(2), "Tiled kernel expects M <= N (transpose D if M > N)");
    D = D.contiguous();
    R = R.contiguous();
    grad_out = grad_out.contiguous();

    const int B = D.size(0);
    const int M = D.size(1);
    const int N = D.size(2);
    const int TM = (M + 31) / 32;
    const int TN = (N + 31) / 32;
    const int M_pad = TM * 32;

    auto grad_D = torch::empty_like(D);
    const auto stream = c10::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES(D.scalar_type(), "soft_dtw_backward_tiled_push", [&] {
        const scalar_t inv_g = static_cast<scalar_t>(1.0 / gamma);
        const size_t border_bytes = static_cast<size_t>(6 * M_pad + 6 * TM) * sizeof(scalar_t);
        const size_t warp_bytes = static_cast<size_t>(2048) * sizeof(scalar_t);
        const int num_warps = choose_tiled_warps(TM, border_bytes, warp_bytes);
        const size_t smem_bytes = border_bytes + static_cast<size_t>(num_warps) * warp_bytes;

        auto kernel = soft_dtw_backward_tiled_push_kernel<scalar_t>;
        configure_dynamic_smem(kernel, smem_bytes);
        kernel<<<B, num_warps * 32, smem_bytes, stream>>>(
            D.data_ptr<scalar_t>(),
            R.data_ptr<scalar_t>(),
            grad_out.data_ptr<scalar_t>(),
            grad_D.data_ptr<scalar_t>(),
            M, N, TM, TN, inv_g);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return grad_D;
}

std::vector<torch::Tensor> soft_dtw_backward_flash_renorm(
    torch::Tensor X, torch::Tensor Y, torch::Tensor R, torch::Tensor grad_out,
    double gamma, bool need_grad_x, bool need_grad_y) {
    TORCH_CHECK(X.is_cuda() && Y.is_cuda() && R.is_cuda() && grad_out.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(X.size(1) <= Y.size(1), "Flash kernel expects M <= N (swap X, Y if M > N)");
    X = X.contiguous();
    Y = Y.contiguous();
    R = R.contiguous();
    grad_out = grad_out.contiguous();

    const int B = X.size(0);
    const int M = X.size(1);
    const int N = Y.size(1);
    const int C = X.size(2);
    const int TM = (M + 31) / 32;
    const int TN = (N + 31) / 32;
    const int M_pad = TM * 32;

    auto grad_X = need_grad_x ? torch::zeros_like(X) : torch::empty({0}, X.options());
    auto grad_Y = need_grad_y ? torch::zeros_like(Y) : torch::empty({0}, Y.options());
    const auto stream = c10::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES(X.scalar_type(), "soft_dtw_backward_flash_renorm", [&] {
        const scalar_t inv_g = static_cast<scalar_t>(1.0 / gamma);
        const size_t border_bytes = static_cast<size_t>(6 * M_pad + 6 * TM) * sizeof(scalar_t);
        const size_t warp_bytes = static_cast<size_t>(2112) * sizeof(scalar_t);
        const int num_warps = choose_tiled_warps(TM, border_bytes, warp_bytes);
        const size_t smem_bytes = border_bytes + static_cast<size_t>(num_warps) * warp_bytes;

        auto kernel = soft_dtw_backward_flash_renorm_kernel<scalar_t>;
        configure_dynamic_smem(kernel, smem_bytes);
        kernel<<<B, num_warps * 32, smem_bytes, stream>>>(
            X.data_ptr<scalar_t>(),
            Y.data_ptr<scalar_t>(),
            R.data_ptr<scalar_t>(),
            grad_out.data_ptr<scalar_t>(),
            need_grad_x ? grad_X.data_ptr<scalar_t>() : nullptr,
            need_grad_y ? grad_Y.data_ptr<scalar_t>() : nullptr,
            M, N, C, TM, TN, inv_g, need_grad_x, need_grad_y);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {grad_X, grad_Y};
}

std::vector<torch::Tensor> soft_dtw_backward_flash_local(
    torch::Tensor X, torch::Tensor Y, torch::Tensor R, torch::Tensor grad_out,
    double gamma, bool need_grad_x, bool need_grad_y) {
    TORCH_CHECK(X.is_cuda() && Y.is_cuda() && R.is_cuda() && grad_out.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(X.size(1) <= Y.size(1), "Flash kernel expects M <= N (swap X, Y if M > N)");
    X = X.contiguous();
    Y = Y.contiguous();
    R = R.contiguous();
    grad_out = grad_out.contiguous();

    const int B = X.size(0);
    const int M = X.size(1);
    const int N = Y.size(1);
    const int C = X.size(2);
    const int TM = (M + 31) / 32;
    const int TN = (N + 31) / 32;
    const int M_pad = TM * 32;

    auto grad_X = need_grad_x ? torch::zeros_like(X) : torch::empty({0}, X.options());
    auto grad_Y = need_grad_y ? torch::zeros_like(Y) : torch::empty({0}, Y.options());
    const auto stream = c10::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES(X.scalar_type(), "soft_dtw_backward_flash_local", [&] {
        const scalar_t inv_g = static_cast<scalar_t>(1.0 / gamma);
        const size_t border_bytes = static_cast<size_t>(6 * M_pad + 6 * TM) * sizeof(scalar_t);
        const size_t warp_bytes = static_cast<size_t>(2112) * sizeof(scalar_t);
        const int num_warps = choose_tiled_warps(TM, border_bytes, warp_bytes);
        const size_t smem_bytes = border_bytes + static_cast<size_t>(num_warps) * warp_bytes;

        auto kernel = soft_dtw_backward_flash_local_kernel<scalar_t>;
        configure_dynamic_smem(kernel, smem_bytes);
        kernel<<<B, num_warps * 32, smem_bytes, stream>>>(
            X.data_ptr<scalar_t>(),
            Y.data_ptr<scalar_t>(),
            R.data_ptr<scalar_t>(),
            grad_out.data_ptr<scalar_t>(),
            need_grad_x ? grad_X.data_ptr<scalar_t>() : nullptr,
            need_grad_y ? grad_Y.data_ptr<scalar_t>() : nullptr,
            M, N, C, TM, TN, inv_g, need_grad_x, need_grad_y);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {grad_X, grad_Y};
}

std::vector<torch::Tensor> soft_dtw_backward_flash_push(
    torch::Tensor X, torch::Tensor Y, torch::Tensor R, torch::Tensor grad_out,
    double gamma, bool need_grad_x, bool need_grad_y) {
    TORCH_CHECK(X.is_cuda() && Y.is_cuda() && R.is_cuda() && grad_out.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(X.size(1) <= Y.size(1), "Flash kernel expects M <= N (swap X, Y if M > N)");
    X = X.contiguous();
    Y = Y.contiguous();
    R = R.contiguous();
    grad_out = grad_out.contiguous();

    const int B = X.size(0);
    const int M = X.size(1);
    const int N = Y.size(1);
    const int C = X.size(2);
    const int TM = (M + 31) / 32;
    const int TN = (N + 31) / 32;
    const int M_pad = TM * 32;

    auto grad_X = need_grad_x ? torch::zeros_like(X) : torch::empty({0}, X.options());
    auto grad_Y = need_grad_y ? torch::zeros_like(Y) : torch::empty({0}, Y.options());
    const auto stream = c10::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES(X.scalar_type(), "soft_dtw_backward_flash_push", [&] {
        const scalar_t inv_g = static_cast<scalar_t>(1.0 / gamma);
        const size_t border_bytes = static_cast<size_t>(6 * M_pad + 6 * TM) * sizeof(scalar_t);
        const size_t warp_bytes = static_cast<size_t>(2112) * sizeof(scalar_t);
        const int num_warps = choose_tiled_warps(TM, border_bytes, warp_bytes);
        const size_t smem_bytes = border_bytes + static_cast<size_t>(num_warps) * warp_bytes;

        auto kernel = soft_dtw_backward_flash_push_kernel<scalar_t>;
        configure_dynamic_smem(kernel, smem_bytes);
        kernel<<<B, num_warps * 32, smem_bytes, stream>>>(
            X.data_ptr<scalar_t>(),
            Y.data_ptr<scalar_t>(),
            R.data_ptr<scalar_t>(),
            grad_out.data_ptr<scalar_t>(),
            need_grad_x ? grad_X.data_ptr<scalar_t>() : nullptr,
            need_grad_y ? grad_Y.data_ptr<scalar_t>() : nullptr,
            M, N, C, TM, TN, inv_g, need_grad_x, need_grad_y);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {grad_X, grad_Y};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward_global",  &soft_dtw_forward_global,  "Soft-DTW Forward (v1: Global Memory Wavefront)");
    m.def("backward_global", &soft_dtw_backward_global, "Soft-DTW Backward (v1: Global Memory Wavefront)");
    m.def("forward_shared",  &soft_dtw_forward_shared,  "Soft-DTW Forward (v2: Shared Memory Rolling Wavefront)");
    m.def("backward_shared", &soft_dtw_backward_shared, "Soft-DTW Backward (v2: Shared Memory E+Q Rolling Wavefront)");
    m.def("forward_fused",   &soft_dtw_forward_fused,   "Soft-DTW Forward (v3: IO-Aware Fused Distance + Wavefront)");
    m.def("forward_tiled",   &soft_dtw_forward_tiled,   "Soft-DTW Forward (v4: 32x32 Warp-Tiled Coalesced + Shuffle)");
    m.def("backward_tiled",  &soft_dtw_backward_tiled,  "Soft-DTW Backward (v4: 32x32 Warp-Tiled Coalesced + Shuffle)");
    m.def("forward_flash",   &soft_dtw_forward_flash,   "Soft-DTW Forward (v5: Flash-SoftDTW 32x32 Fused Tile + Shuffle)");
    m.def("backward_flash",  &soft_dtw_backward_flash,  "Soft-DTW Backward (v5: Flash-SoftDTW Fused Direct grad_X/grad_Y)");
    m.def("backward_tiled_renorm", &soft_dtw_backward_tiled_renorm);
    m.def("backward_tiled_local", &soft_dtw_backward_tiled_local);
    m.def("backward_tiled_push", &soft_dtw_backward_tiled_push);
    m.def("backward_flash_renorm", &soft_dtw_backward_flash_renorm);
    m.def("backward_flash_local", &soft_dtw_backward_flash_local);
    m.def("backward_flash_push", &soft_dtw_backward_flash_push);
}
