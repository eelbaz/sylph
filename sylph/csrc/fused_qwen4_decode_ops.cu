// Fused Blackwell sm_121 decode kernels for Qwen4-35B-A3B (CUDA 13.x, pure BF16, FP32 acc).
//
// Targets three high-frequency decode hot paths in vLLM Qwen4Exp (40 layers):
//   1. fused_router_topk_bf16 (40x/step):
//        BF16 router GEMV -> FP32 softmax -> deterministic top-k -> optional renormalize.
//        Provides both Two-Stage (all-48-SM 256-bit GEMV -> L2-resident softmax+topk)
//        and Single-CTA (1-block 1024-thread SMEM-resident, zero global intermediate)
//        implementations for direct latency comparison.
//   2. fused_shared_expert_bf16 (40x/step):
//        Fuses Qwen4ExpSparseMoeBlock.shared_expert + shared_expert_gate + residual add
//        into 2 256-bit weight-reuse kernels:
//          K1: gate_up_proj + SiLU*up AND shared_expert_gate + sigmoid (in parallel!)
//          K2: down_proj * sigmoid(gate) + optional out_add
//   3. fused_hc_pre_mix / fused_hc_post_mix / fused_hc_combine_and_mix (80x/step):
//        Exact vLLM Qwen4Exp GatedResidual HyperConnection math:
//          - hc_combine: res + (block + sigmoid(shared_gate)*shared) * (2*sigmoid(inj/HC))
//          - hc_combine_norm: fused combine + GroupedGemmaRMSNorm (1 + w) per stream
//          - hc_down_silu_inject: 256-bit coop-K down_proj/HC + SiLU + block_inject
//          - hc_up_gate_mix: 256-bit half-warp up_proj + sigmoid + gated mean over HC streams
//
// Guarantees:
//   - 100% bit-exact batch invariance (torch.equal for M = 1, 2, ..., 8, ...):
//       every token uses identical fixed IEEE-754 FP32 reduction order (__fmaf_rn,
//       __fadd_rn, __fmul_rn, __fdiv_rn, __float2bfloat16_rn) with kernel dispatch
//       depending only on (shape, alignment), never on M. Native 1-pass BM in {1..8}
//       weight reuse (chunks by 8 + tail 1..7) for M=8 DFlash2 verify.
//   - 100% CUDA-graph safe across multiple pools: ZERO static/global scratch buffers.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

struct __align__(32) u32x8 {
    uint4 lo;
    uint4 hi;
};

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_nc_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ u32x8 ld_cs_u8(const u32x8* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    u32x8 v;
    asm volatile("ld.global.cs.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
                   "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
                 : "l"(ptr));
    return v;
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    u32x8 v;
    v.lo = ld_cs_u4(p);
    v.hi = ld_cs_u4(p + 1);
    return v;
#endif
}

__device__ __forceinline__ u32x8 ld_evf_u8(const u32x8* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    u32x8 v;
    asm volatile("ld.global.nc.L1::evict_first.L2::evict_first.v8.b32 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
                   "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
                 : "l"(ptr));
    return v;
#else
    return ld_cs_u8(ptr);
#endif
}

__device__ __forceinline__ u32x8 ld_nc_u8(const u32x8* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    u32x8 v;
    asm volatile("ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
                   "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
                 : "l"(ptr));
    return v;
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    u32x8 v;
    v.lo = ld_nc_u4(p);
    v.hi = ld_nc_u4(p + 1);
    return v;
#endif
}

__device__ __forceinline__ void fma8_rn(
    const uint4& wv, const uint4& xv, float& acc0, float& acc1) {
    const bf162* wp = reinterpret_cast<const bf162*>(&wv);
    const bf162* xp = reinterpret_cast<const bf162*>(&xv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 wf = __bfloat1622float2(wp[i]);
        float2 xf = __bfloat1622float2(xp[i]);
        acc0 = __fmaf_rn(wf.x, xf.x, acc0);
        acc1 = __fmaf_rn(wf.y, xf.y, acc1);
    }
}

__device__ __forceinline__ float warp_reduce_sum_rn(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = __fadd_rn(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float half_warp_reduce_sum_rn(float val) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        val = __fadd_rn(val, __shfl_down_sync(0xffffffff, val, offset, 16));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xffffffff, val, offset);
        val = other > val ? other : val;
    }
    return val;
}

__device__ __forceinline__ void warp_reduce_argmax(float& val, int& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float o_val = __shfl_down_sync(0xffffffff, val, offset);
        int o_idx = __shfl_down_sync(0xffffffff, idx, offset);
        if (o_val > val || (o_val == val && o_idx < idx)) {
            val = o_val;
            idx = o_idx;
        }
    }
}

__device__ __forceinline__ float sigmoid_rn(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

__device__ __forceinline__ float silu_rn(float x) {
    return __fmul_rn(x, sigmoid_rn(x));
}

// Host chunking helper: native 1-pass BM in {1..8} weight reuse (chunks by 8 + exact tail 1..7).
template <typename LaunchFn>
static inline void launch_bm_chunks(int64_t M, LaunchFn&& fn) {
    constexpr int64_t MAX_GRID_Y = 65535;
    int64_t m_off = 0;
    while (m_off < M) {
        const int64_t rem = M - m_off;
        if (rem >= 8) {
            const int64_t chunks = std::min<int64_t>(rem / 8, MAX_GRID_Y);
            fn(std::integral_constant<int, 8>{}, m_off, static_cast<int>(chunks));
            m_off += chunks * 8;
        } else {
            switch (rem) {
                case 7: fn(std::integral_constant<int, 7>{}, m_off, 1); break;
                case 6: fn(std::integral_constant<int, 6>{}, m_off, 1); break;
                case 5: fn(std::integral_constant<int, 5>{}, m_off, 1); break;
                case 4: fn(std::integral_constant<int, 4>{}, m_off, 1); break;
                case 3: fn(std::integral_constant<int, 3>{}, m_off, 1); break;
                case 2: fn(std::integral_constant<int, 2>{}, m_off, 1); break;
                default: fn(std::integral_constant<int, 1>{}, m_off, 1); break;
            }
            m_off += rem;
        }
    }
}

// =============================================================================
// 1. FUSED ROUTER + SOFTMAX + TOP-K + RENORMALIZE
// =============================================================================

// Stage 1A (256-bit coop-K, 4 warps = 128 threads/block, 1 block per expert row).
// For NE=256, H=2048: 256 blocks across 48 SMs, 1 v8.b32 load per thread.
template <int BM, int NW_K>
__global__ void router_gemv_coop256_fp32_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    float* __restrict__ logits,
    int NE, int K_vec16) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int m_base = blockIdx.y * BM;
    const int row = blockIdx.x;
    if (row >= NE) return;

    const u32x8* x_v = reinterpret_cast<const u32x8*>(x) + (size_t)m_base * K_vec16;
    const u32x8* wr = reinterpret_cast<const u32x8*>(w) + (size_t)row * K_vec16;

    float acc0[BM], acc1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc0[m] = 0.f;
        acc1[m] = 0.f;
    }

    constexpr int STRIDE = NW_K * 32;
    for (int k = tid; k < K_vec16; k += STRIDE) {
        u32x8 wreg = ld_evf_u8(wr + k);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            u32x8 xreg = ld_nc_u8(x_v + (size_t)m * K_vec16 + k);
            fma8_rn(wreg.lo, xreg.lo, acc0[m], acc1[m]);
            fma8_rn(wreg.hi, xreg.hi, acc0[m], acc1[m]);
        }
    }

    __shared__ float smem[NW_K][BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        float s = warp_reduce_sum_rn(__fadd_rn(acc0[m], acc1[m]));
        if (lane == 0) smem[warp][m] = s;
    }
    __syncthreads();

    if (warp == 0 && lane < BM) {
        float total = 0.f;
        #pragma unroll
        for (int w_idx = 0; w_idx < NW_K; ++w_idx) {
            total = __fadd_rn(total, smem[w_idx][lane]);
        }
        logits[(size_t)(m_base + lane) * NE + row] = total;
    }
}

// Stage 1B (128-bit coop-K fallback for H % 8 == 0, H % 16 != 0).
template <int BM, int NW_K>
__global__ void router_gemv_coop128_fp32_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    float* __restrict__ logits,
    int NE, int K_vec8) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int m_base = blockIdx.y * BM;
    const int row = blockIdx.x;
    if (row >= NE) return;

    const uint4* x_v = reinterpret_cast<const uint4*>(x) + (size_t)m_base * K_vec8;
    const uint4* wr = reinterpret_cast<const uint4*>(w) + (size_t)row * K_vec8;

    float acc0[BM], acc1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc0[m] = 0.f;
        acc1[m] = 0.f;
    }

    constexpr int STRIDE = NW_K * 32;
    for (int k = tid; k < K_vec8; k += STRIDE) {
        uint4 wreg = ld_cs_u4(wr + k);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            uint4 xreg = ld_nc_u4(x_v + (size_t)m * K_vec8 + k);
            fma8_rn(wreg, xreg, acc0[m], acc1[m]);
        }
    }

    __shared__ float smem[NW_K][BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        float s = warp_reduce_sum_rn(__fadd_rn(acc0[m], acc1[m]));
        if (lane == 0) smem[warp][m] = s;
    }
    __syncthreads();

    if (warp == 0 && lane < BM) {
        float total = 0.f;
        #pragma unroll
        for (int w_idx = 0; w_idx < NW_K; ++w_idx) {
            total = __fadd_rn(total, smem[w_idx][lane]);
        }
        logits[(size_t)(m_base + lane) * NE + row] = total;
    }
}

// Stage 1C (scalar fallback for arbitrary H).
template <int BM>
__global__ void router_gemv_scalar_fp32_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    float* __restrict__ logits,
    int NE, int K) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int m_base = blockIdx.y * BM;
    const int row = blockIdx.x * 4 + warp;
    if (row >= NE) return;

    const bf16* xb = x + (size_t)m_base * K;
    const bf16* wr = w + (size_t)row * K;

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.f;

    for (int k = lane; k < K; k += 32) {
        float wf = __bfloat162float(wr[k]);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            acc[m] = __fmaf_rn(wf, __bfloat162float(xb[(size_t)m * K + k]), acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        float s = warp_reduce_sum_rn(acc[m]);
        if (lane == 0) logits[(size_t)(m_base + m) * NE + row] = s;
    }
}

// Stage 2: Exact FP32 softmax + deterministic top-k + optional renormalize.
// 1 block of 256 threads (8 warps) per token -> 100% independent per token (batch-invariant).
// Fast register path for NE <= 256; dynamic-SMEM path for 256 < NE <= 2048.
__global__ void softmax_topk_fp32_fast256_kernel(
    const float* __restrict__ logits,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int NE, int topk, bool renormalize) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float* row = logits + (size_t)m * NE;
    float val = (tid < NE) ? row[tid] : -FLT_MAX;

    // 1. Block max (fixed order across 8 warps)
    float wmax = warp_reduce_max(val);
    __shared__ float s_buf[8];
    if (lane == 0) s_buf[warp] = wmax;
    __syncthreads();

    __shared__ float s_scalar;
    if (tid == 0) {
        float mx = s_buf[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (s_buf[i] > mx) mx = s_buf[i];
        }
        s_scalar = mx;
    }
    __syncthreads();
    const float max_l = s_scalar;

    // 2. Exp + fixed-order block sum
    float e = (tid < NE) ? expf(__fsub_rn(val, max_l)) : 0.f;
    float wsum = warp_reduce_sum_rn(e);
    if (lane == 0) s_buf[warp] = wsum;
    __syncthreads();

    if (tid == 0) {
        float total = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            total = __fadd_rn(total, s_buf[i]);
        }
        s_scalar = total;
    }
    __syncthreads();
    const float sum_exp = s_scalar;

    float my_p = (tid < NE) ? __fdiv_rn(e, sum_exp) : -1.f;
    int my_id = tid;

    // 3. Deterministic top-k extraction (larger prob wins; exact tie -> smaller expert id).
    // Fast 3-barrier hierarchical path for topk <= 8:
    //   each of the 8 warps extracts its local top-k in registers (ZERO __syncthreads),
    //   1 __syncthreads, then warp 0 merges the <=64 candidates purely via warp shuffles!
    if (topk <= 8) {
        __shared__ float s_cand_v[64];
        __shared__ int s_cand_i[64];
        __shared__ float s_top_w[8];
        __shared__ int32_t s_top_i[8];

        for (int k = 0; k < topk; ++k) {
            float bv = my_p;
            int bi = my_id;
            warp_reduce_argmax(bv, bi);
            int win_i = __shfl_sync(0xffffffff, bi, 0);
            if (lane == 0) {
                s_cand_v[warp * topk + k] = bv;
                s_cand_i[warp * topk + k] = bi;
            }
            if (my_id == win_i) my_p = -1.f;
        }
        __syncthreads();

        if (warp == 0) {
            const int n_cand = 8 * topk;
            float c0_v = (lane < n_cand) ? s_cand_v[lane] : -1.f;
            int   c0_i = (lane < n_cand) ? s_cand_i[lane] : NE;
            float c1_v = (lane + 32 < n_cand) ? s_cand_v[lane + 32] : -1.f;
            int   c1_i = (lane + 32 < n_cand) ? s_cand_i[lane + 32] : NE;

            for (int k = 0; k < topk; ++k) {
                bool pick1 = (c1_v > c0_v) || (c1_v == c0_v && c1_i < c0_i);
                float bv = pick1 ? c1_v : c0_v;
                int   bi = pick1 ? c1_i : c0_i;
                warp_reduce_argmax(bv, bi);
                int win_i = __shfl_sync(0xffffffff, bi, 0);
                if (lane == 0) {
                    s_top_w[k] = bv;
                    s_top_i[k] = bi;
                }
                if (c0_i == win_i) c0_v = -1.f;
                if (c1_i == win_i) c1_v = -1.f;
            }
            if (lane == 0 && renormalize) {
                float top_sum = 0.f;
                for (int k = 0; k < topk; ++k) top_sum = __fadd_rn(top_sum, s_top_w[k]);
                for (int k = 0; k < topk; ++k) s_top_w[k] = __fdiv_rn(s_top_w[k], top_sum);
            }
            __syncwarp();
            if (lane < topk) {
                topk_weights[(size_t)m * topk + lane] = s_top_w[lane];
                topk_ids[(size_t)m * topk + lane] = s_top_i[lane];
            }
        }
        return;
    }

    __shared__ float s_wval[8];
    __shared__ int s_widx[8];
    __shared__ int s_win_id;
    __shared__ float s_top_w[32];
    __shared__ int32_t s_top_i[32];

    for (int k = 0; k < topk; ++k) {
        float bv = my_p;
        int bi = my_id;
        warp_reduce_argmax(bv, bi);
        if (lane == 0) {
            s_wval[warp] = bv;
            s_widx[warp] = bi;
        }
        __syncthreads();

        if (tid == 0) {
            float best_v = s_wval[0];
            int best_i = s_widx[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                float ov = s_wval[w];
                int oi = s_widx[w];
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            s_win_id = best_i;
            s_top_w[k] = best_v;
            s_top_i[k] = best_i;
        }
        __syncthreads();

        if (tid == s_win_id) {
            my_p = -1.f;
        }
    }

    // 4. Optional renormalize + write outputs
    if (tid == 0) {
        if (renormalize) {
            float top_sum = 0.f;
            for (int k = 0; k < topk; ++k) {
                top_sum = __fadd_rn(top_sum, s_top_w[k]);
            }
            for (int k = 0; k < topk; ++k) {
                s_top_w[k] = __fdiv_rn(s_top_w[k], top_sum);
            }
        }
    }
    __syncthreads();

    if (tid < topk) {
        topk_weights[(size_t)m * topk + tid] = s_top_w[tid];
        topk_ids[(size_t)m * topk + tid] = s_top_i[tid];
    }
}

// General NE > 256 fallback (uses dynamic shared memory for probs).
__global__ void softmax_topk_fp32_general_kernel(
    const float* __restrict__ logits,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int NE, int topk, bool renormalize) {
    extern __shared__ float s_prob[];
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* row = logits + (size_t)m * NE;

    float lmax = -FLT_MAX;
    for (int i = tid; i < NE; i += 256) {
        float v = row[i];
        if (v > lmax) lmax = v;
    }
    float wmax = warp_reduce_max(lmax);
    __shared__ float s_buf[8];
    if (lane == 0) s_buf[warp] = wmax;
    __syncthreads();

    __shared__ float s_scalar;
    if (tid == 0) {
        float mx = s_buf[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) if (s_buf[i] > mx) mx = s_buf[i];
        s_scalar = mx;
    }
    __syncthreads();
    const float max_l = s_scalar;

    float lsum = 0.f;
    for (int i = tid; i < NE; i += 256) {
        float e = expf(__fsub_rn(row[i], max_l));
        s_prob[i] = e;
        lsum = __fadd_rn(lsum, e);
    }
    float wsum = warp_reduce_sum_rn(lsum);
    if (lane == 0) s_buf[warp] = wsum;
    __syncthreads();

    if (tid == 0) {
        float total = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) total = __fadd_rn(total, s_buf[i]);
        s_scalar = total;
    }
    __syncthreads();
    const float sum_exp = s_scalar;

    for (int i = tid; i < NE; i += 256) {
        s_prob[i] = __fdiv_rn(s_prob[i], sum_exp);
    }
    __syncthreads();

    __shared__ float s_wval[8];
    __shared__ int s_widx[8];
    __shared__ float s_top_w[32];
    __shared__ int32_t s_top_i[32];

    for (int k = 0; k < topk; ++k) {
        float bv = -1.f;
        int bi = NE;
        for (int i = tid; i < NE; i += 256) {
            float p = s_prob[i];
            if (p > bv || (p == bv && i < bi)) {
                bv = p;
                bi = i;
            }
        }
        warp_reduce_argmax(bv, bi);
        if (lane == 0) {
            s_wval[warp] = bv;
            s_widx[warp] = bi;
        }
        __syncthreads();

        if (tid == 0) {
            float best_v = s_wval[0];
            int best_i = s_widx[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                float ov = s_wval[w];
                int oi = s_widx[w];
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            s_prob[best_i] = -1.f;
            s_top_w[k] = best_v;
            s_top_i[k] = best_i;
        }
        __syncthreads();
    }

    if (tid == 0 && renormalize) {
        float top_sum = 0.f;
        for (int k = 0; k < topk; ++k) top_sum = __fadd_rn(top_sum, s_top_w[k]);
        for (int k = 0; k < topk; ++k) s_top_w[k] = __fdiv_rn(s_top_w[k], top_sum);
    }
    __syncthreads();

    if (tid < topk) {
        topk_weights[(size_t)m * topk + tid] = s_top_w[tid];
        topk_ids[(size_t)m * topk + tid] = s_top_i[tid];
    }
}

// Single-CTA 1-kernel router + softmax + top-k (ZERO global memory intermediate).
// 1 block of 1024 threads (32 warps) per BM-token chunk; handles NE <= 256, H % 16 == 0.
template <int BM>
__global__ void __launch_bounds__(1024, 1) router_topk_single_cta_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int NE, int K_vec16, int topk, bool renormalize) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;  // 0..31
    const int m_base = blockIdx.y * BM;

    __shared__ float s_logits[BM][256];

    const u32x8* x_v = reinterpret_cast<const u32x8*>(x) + (size_t)m_base * K_vec16;

    // Phase 1: 32 warps compute all NE <= 256 rows with 256-bit weight reuse across BM.
    for (int row = warp; row < NE; row += 32) {
        const u32x8* wr = reinterpret_cast<const u32x8*>(w) + (size_t)row * K_vec16;
        float acc0[BM], acc1[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            acc0[m] = 0.f;
            acc1[m] = 0.f;
        }
        const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
        const uint4* xv4 = reinterpret_cast<const uint4*>(x_v);
        const int K_vec8 = K_vec16 * 2;
        for (int k = lane; k < K_vec16; k += 32) {
            const int k2 = k * 2;
            uint4 wlo = ld_cs_u4(wr4 + k2);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                uint4 xlo = ld_nc_u4(xv4 + (size_t)m * K_vec8 + k2);
                fma8_rn(wlo, xlo, acc0[m], acc1[m]);
            }
            uint4 whi = ld_cs_u4(wr4 + k2 + 1);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                uint4 xhi = ld_nc_u4(xv4 + (size_t)m * K_vec8 + k2 + 1);
                fma8_rn(whi, xhi, acc0[m], acc1[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float s = warp_reduce_sum_rn(__fadd_rn(acc0[m], acc1[m]));
            if (lane == 0) s_logits[m][row] = s;
        }
    }
    __syncthreads();

    // Phase 2: up to 4 tokens run 256-thread softmax + top-k in parallel per pass
    // (1 pass for BM <= 4, 2 passes for 5 <= BM <= 8; zero extra global DRAM reads).
    const int sub_tok = tid >> 8; // 0..3
    const int ltid = tid & 255;   // 0..255
    const int lwarp = ltid >> 5;  // 0..7

    __shared__ float s_buf[4][8];
    __shared__ float s_scalar[4];
    __shared__ float s_wval[4][8];
    __shared__ int s_widx[4][8];
    __shared__ int s_win_id[4];
    __shared__ float s_top_w[4][32];
    __shared__ int32_t s_top_i[4][32];

    for (int tok_base = 0; tok_base < BM; tok_base += 4) {
        const int tok = tok_base + sub_tok;
        const bool active = (tok < BM);

        float val = (active && ltid < NE) ? s_logits[tok][ltid] : -FLT_MAX;
        float wmax = warp_reduce_max(val);
        if (active && lane == 0) s_buf[sub_tok][lwarp] = wmax;
        __syncthreads();

        if (active && ltid == 0) {
            float mx = s_buf[sub_tok][0];
            #pragma unroll
            for (int i = 1; i < 8; ++i) if (s_buf[sub_tok][i] > mx) mx = s_buf[sub_tok][i];
            s_scalar[sub_tok] = mx;
        }
        __syncthreads();

        float e = (active && ltid < NE) ? expf(__fsub_rn(val, s_scalar[sub_tok])) : 0.f;
        float wsum = warp_reduce_sum_rn(e);
        if (active && lane == 0) s_buf[sub_tok][lwarp] = wsum;
        __syncthreads();

        if (active && ltid == 0) {
            float total = 0.f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) total = __fadd_rn(total, s_buf[sub_tok][i]);
            s_scalar[sub_tok] = total;
        }
        __syncthreads();

        float my_p = (active && ltid < NE) ? __fdiv_rn(e, s_scalar[sub_tok]) : -1.f;
        int my_id = ltid;

        for (int k = 0; k < topk; ++k) {
            float bv = my_p;
            int bi = my_id;
            warp_reduce_argmax(bv, bi);
            if (active && lane == 0) {
                s_wval[sub_tok][lwarp] = bv;
                s_widx[sub_tok][lwarp] = bi;
            }
            __syncthreads();

            if (active && ltid == 0) {
                float best_v = s_wval[sub_tok][0];
                int best_i = s_widx[sub_tok][0];
                #pragma unroll
                for (int w_i = 1; w_i < 8; ++w_i) {
                    float ov = s_wval[sub_tok][w_i];
                    int oi = s_widx[sub_tok][w_i];
                    if (ov > best_v || (ov == best_v && oi < best_i)) {
                        best_v = ov;
                        best_i = oi;
                    }
                }
                s_win_id[sub_tok] = best_i;
                s_top_w[sub_tok][k] = best_v;
                s_top_i[sub_tok][k] = best_i;
            }
            __syncthreads();

            if (active && ltid == s_win_id[sub_tok]) {
                my_p = -1.f;
            }
        }

        if (active && ltid == 0 && renormalize) {
            float top_sum = 0.f;
            for (int k = 0; k < topk; ++k) top_sum = __fadd_rn(top_sum, s_top_w[sub_tok][k]);
            for (int k = 0; k < topk; ++k) s_top_w[sub_tok][k] = __fdiv_rn(s_top_w[sub_tok][k], top_sum);
        }
        __syncthreads();

        if (active && ltid < topk) {
            topk_weights[(size_t)(m_base + tok) * topk + ltid] = s_top_w[sub_tok][ltid];
            topk_ids[(size_t)(m_base + tok) * topk + ltid] = s_top_i[sub_tok][ltid];
        }
        if (tok_base + 4 < BM) {
            __syncthreads();
        }
    }
}

template <int BM>
static inline void launch_router_gemv_chunk(
    int mode, const bf16* x, const bf16* w, float* logits,
    int grid_y, int NE, int H, cudaStream_t stream) {
    if (mode == 2) {
        dim3 grid(NE, grid_y);
        router_gemv_coop256_fp32_kernel<BM, 4><<<grid, 128, 0, stream>>>(x, w, logits, NE, H >> 4);
    } else if (mode == 1) {
        dim3 grid(NE, grid_y);
        router_gemv_coop128_fp32_kernel<BM, 4><<<grid, 128, 0, stream>>>(x, w, logits, NE, H >> 3);
    } else {
        dim3 grid((NE + 3) >> 2, grid_y);
        router_gemv_scalar_fp32_kernel<BM><<<grid, 128, 0, stream>>>(x, w, logits, NE, H);
    }
}

std::tuple<torch::Tensor, torch::Tensor> fused_router_topk_bf16_two_stage_cuda(
    torch::Tensor x, torch::Tensor w_gate, int64_t topk, bool renormalize) {
    TORCH_CHECK(x.is_cuda() && w_gate.is_cuda(), "fused_router_topk_bf16: CUDA tensors required");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w_gate.scalar_type() == torch::kBFloat16,
                "fused_router_topk_bf16: expected bfloat16");
    TORCH_CHECK(x.dim() == 2 && w_gate.dim() == 2, "fused_router_topk_bf16: expected 2D tensors");
    TORCH_CHECK(x.is_contiguous() && w_gate.is_contiguous(), "fused_router_topk_bf16: contiguous required");
    TORCH_CHECK(x.size(1) == w_gate.size(1), "fused_router_topk_bf16: H mismatch");
    const int64_t M = x.size(0);
    const int64_t H = x.size(1);
    const int64_t NE = w_gate.size(0);
    TORCH_CHECK(topk >= 1 && topk <= 32 && topk <= NE, "fused_router_topk_bf16: invalid topk");

    auto topk_weights = torch::empty({M, topk}, x.options().dtype(torch::kFloat32));
    auto topk_ids = torch::empty({M, topk}, x.options().dtype(torch::kInt32));
    if (M == 0) return {topk_weights, topk_ids};

    auto logits = torch::empty({M, NE}, x.options().dtype(torch::kFloat32));
    auto stream = at::cuda::getCurrentCUDAStream();

    const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
    const bf16* wp = reinterpret_cast<const bf16*>(w_gate.data_ptr());
    float* lp = logits.data_ptr<float>();

    const bool align32 = ((reinterpret_cast<uintptr_t>(xp) & 31u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(wp) & 31u) == 0);
    const bool align16 = ((reinterpret_cast<uintptr_t>(xp) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(wp) & 15u) == 0);
    const int mode = ((H & 15) == 0 && align32) ? 2 : (((H & 7) == 0 && align16) ? 1 : 0);

    launch_bm_chunks(M, [&](auto bm_tag, int64_t m_off, int chunks) {
        constexpr int BM = decltype(bm_tag)::value;
        const bf16* x_cur = xp + (size_t)m_off * H;
        float* l_cur = lp + (size_t)m_off * NE;
        launch_router_gemv_chunk<BM>(mode, x_cur, wp, l_cur, chunks, (int)NE, (int)H, stream);
    });

    if (NE <= 256) {
        softmax_topk_fp32_fast256_kernel<<<(unsigned int)M, 256, 0, stream>>>(
            lp, topk_weights.data_ptr<float>(), topk_ids.data_ptr<int32_t>(),
            (int)NE, (int)topk, renormalize);
    } else {
        TORCH_CHECK(NE <= 4096, "fused_router_topk_bf16: NE > 4096 not supported");
        size_t smem_bytes = (size_t)NE * sizeof(float);
        softmax_topk_fp32_general_kernel<<<(unsigned int)M, 256, smem_bytes, stream>>>(
            lp, topk_weights.data_ptr<float>(), topk_ids.data_ptr<int32_t>(),
            (int)NE, (int)topk, renormalize);
    }
    return {topk_weights, topk_ids};
}

std::tuple<torch::Tensor, torch::Tensor> fused_router_topk_bf16_single_cta_cuda(
    torch::Tensor x, torch::Tensor w_gate, int64_t topk, bool renormalize) {
    TORCH_CHECK(x.is_cuda() && w_gate.is_cuda(), "fused_router_topk_bf16_single_cta: CUDA required");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w_gate.scalar_type() == torch::kBFloat16,
                "fused_router_topk_bf16_single_cta: expected bfloat16");
    TORCH_CHECK(x.dim() == 2 && w_gate.dim() == 2 && x.is_contiguous() && w_gate.is_contiguous(),
                "fused_router_topk_bf16_single_cta: contiguous 2D tensors required");
    const int64_t M = x.size(0);
    const int64_t H = x.size(1);
    const int64_t NE = w_gate.size(0);
    TORCH_CHECK(H == w_gate.size(1), "H mismatch");
    TORCH_CHECK(topk >= 1 && topk <= 32 && topk <= NE, "invalid topk");

    const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
    const bf16* wp = reinterpret_cast<const bf16*>(w_gate.data_ptr());
    const bool align32 = ((reinterpret_cast<uintptr_t>(xp) & 31u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(wp) & 31u) == 0);
    if (NE > 256 || (H & 15) != 0 || !align32) {
        return fused_router_topk_bf16_two_stage_cuda(x, w_gate, topk, renormalize);
    }

    auto topk_weights = torch::empty({M, topk}, x.options().dtype(torch::kFloat32));
    auto topk_ids = torch::empty({M, topk}, x.options().dtype(torch::kInt32));
    if (M == 0) return {topk_weights, topk_ids};

    auto stream = at::cuda::getCurrentCUDAStream();
    float* twp = topk_weights.data_ptr<float>();
    int32_t* tip = topk_ids.data_ptr<int32_t>();

    launch_bm_chunks(M, [&](auto bm_tag, int64_t m_off, int chunks) {
        constexpr int BM = decltype(bm_tag)::value;
        const bf16* x_cur = xp + (size_t)m_off * H;
        float* tw_cur = twp + (size_t)m_off * topk;
        int32_t* ti_cur = tip + (size_t)m_off * topk;
        dim3 grid(1, (unsigned int)chunks);
        router_topk_single_cta_kernel<BM><<<grid, 1024, 0, stream>>>(
            x_cur, wp, tw_cur, ti_cur, (int)NE, (int)(H >> 4), (int)topk, renormalize);
    });
    return {topk_weights, topk_ids};
}

// =============================================================================
// 2. FUSED SHARED EXPERT (Qwen4ExpSparseMoeBlock.shared_expert + shared_expert_gate)
// =============================================================================

// Kernel 1 (256-bit coop-K, 4 warps = 128 threads/block):
//   Blocks 0..I-1: gate_proj[i] + up_proj[i] sharing x[m] in registers -> silu(g) * u -> inter[m, i]
//   Block I:       shared_expert_gate[0] -> sigmoid(dot) -> gate_scale[m] (FP32)
template <int BM, int NW_K>
__global__ void shared_gu_silu_gate_coop256_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w_gu,
    const bf16* __restrict__ w_gate,
    bf16* __restrict__ inter,
    float* __restrict__ gate_scale,
    int I, int K_vec16) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int m_base = blockIdx.y * BM;
    const int bid = blockIdx.x;

    const u32x8* x_v = reinterpret_cast<const u32x8*>(x) + (size_t)m_base * K_vec16;
    constexpr int STRIDE = NW_K * 32;

    if (bid < I) {
        const u32x8* wg = reinterpret_cast<const u32x8*>(w_gu) + (size_t)bid * K_vec16;
        const u32x8* wu = reinterpret_cast<const u32x8*>(w_gu) + (size_t)(I + bid) * K_vec16;

        float g0[BM], g1[BM], u0[BM], u1[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            g0[m] = 0.f; g1[m] = 0.f;
            u0[m] = 0.f; u1[m] = 0.f;
        }

        for (int k = tid; k < K_vec16; k += STRIDE) {
            u32x8 wg_r = ld_evf_u8(wg + k);
            u32x8 wu_r = ld_evf_u8(wu + k);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                u32x8 xr = ld_nc_u8(x_v + (size_t)m * K_vec16 + k);
                fma8_rn(wg_r.lo, xr.lo, g0[m], g1[m]);
                fma8_rn(wg_r.hi, xr.hi, g0[m], g1[m]);
                fma8_rn(wu_r.lo, xr.lo, u0[m], u1[m]);
                fma8_rn(wu_r.hi, xr.hi, u0[m], u1[m]);
            }
        }

        __shared__ float sm_g[NW_K][BM];
        __shared__ float sm_u[NW_K][BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float sg = warp_reduce_sum_rn(__fadd_rn(g0[m], g1[m]));
            float su = warp_reduce_sum_rn(__fadd_rn(u0[m], u1[m]));
            if (lane == 0) {
                sm_g[warp][m] = sg;
                sm_u[warp][m] = su;
            }
        }
        __syncthreads();

        if (warp == 0 && lane < BM) {
            float tg = 0.f, tu = 0.f;
            #pragma unroll
            for (int w_i = 0; w_i < NW_K; ++w_i) {
                tg = __fadd_rn(tg, sm_g[w_i][lane]);
                tu = __fadd_rn(tu, sm_u[w_i][lane]);
            }
            float act = __fmul_rn(silu_rn(tg), tu);
            inter[(size_t)(m_base + lane) * I + bid] = __float2bfloat16_rn(act);
        }
    } else if (bid == I) {
        const u32x8* wgt = reinterpret_cast<const u32x8*>(w_gate);
        float a0[BM], a1[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) { a0[m] = 0.f; a1[m] = 0.f; }

        for (int k = tid; k < K_vec16; k += STRIDE) {
            u32x8 wr = ld_cs_u8(wgt + k);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                u32x8 xr = ld_nc_u8(x_v + (size_t)m * K_vec16 + k);
                fma8_rn(wr.lo, xr.lo, a0[m], a1[m]);
                fma8_rn(wr.hi, xr.hi, a0[m], a1[m]);
            }
        }

        __shared__ float sm_s[NW_K][BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float s = warp_reduce_sum_rn(__fadd_rn(a0[m], a1[m]));
            if (lane == 0) sm_s[warp][m] = s;
        }
        __syncthreads();

        if (warp == 0 && lane < BM) {
            float total = 0.f;
            #pragma unroll
            for (int w_i = 0; w_i < NW_K; ++w_i) total = __fadd_rn(total, sm_s[w_i][lane]);
            gate_scale[m_base + lane] = sigmoid_rn(total);
        }
    }
}

// Kernel 1 (128-bit fallback for H % 8 == 0, H % 16 != 0).
template <int BM, int NW_K>
__global__ void shared_gu_silu_gate_coop128_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w_gu,
    const bf16* __restrict__ w_gate,
    bf16* __restrict__ inter,
    float* __restrict__ gate_scale,
    int I, int K_vec8) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int m_base = blockIdx.y * BM;
    const int bid = blockIdx.x;

    const uint4* x_v = reinterpret_cast<const uint4*>(x) + (size_t)m_base * K_vec8;
    constexpr int STRIDE = NW_K * 32;

    if (bid < I) {
        const uint4* wg = reinterpret_cast<const uint4*>(w_gu) + (size_t)bid * K_vec8;
        const uint4* wu = reinterpret_cast<const uint4*>(w_gu) + (size_t)(I + bid) * K_vec8;

        float g0[BM], g1[BM], u0[BM], u1[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) { g0[m] = g1[m] = u0[m] = u1[m] = 0.f; }

        for (int k = tid; k < K_vec8; k += STRIDE) {
            uint4 wg_r = ld_cs_u4(wg + k);
            uint4 wu_r = ld_cs_u4(wu + k);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                uint4 xr = ld_nc_u4(x_v + (size_t)m * K_vec8 + k);
                fma8_rn(wg_r, xr, g0[m], g1[m]);
                fma8_rn(wu_r, xr, u0[m], u1[m]);
            }
        }

        __shared__ float sm_g[NW_K][BM];
        __shared__ float sm_u[NW_K][BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float sg = warp_reduce_sum_rn(__fadd_rn(g0[m], g1[m]));
            float su = warp_reduce_sum_rn(__fadd_rn(u0[m], u1[m]));
            if (lane == 0) { sm_g[warp][m] = sg; sm_u[warp][m] = su; }
        }
        __syncthreads();

        if (warp == 0 && lane < BM) {
            float tg = 0.f, tu = 0.f;
            #pragma unroll
            for (int w_i = 0; w_i < NW_K; ++w_i) {
                tg = __fadd_rn(tg, sm_g[w_i][lane]);
                tu = __fadd_rn(tu, sm_u[w_i][lane]);
            }
            inter[(size_t)(m_base + lane) * I + bid] = __float2bfloat16_rn(__fmul_rn(silu_rn(tg), tu));
        }
    } else if (bid == I) {
        const uint4* wgt = reinterpret_cast<const uint4*>(w_gate);
        float a0[BM], a1[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) { a0[m] = a1[m] = 0.f; }
        for (int k = tid; k < K_vec8; k += STRIDE) {
            uint4 wr = ld_cs_u4(wgt + k);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                uint4 xr = ld_nc_u4(x_v + (size_t)m * K_vec8 + k);
                fma8_rn(wr, xr, a0[m], a1[m]);
            }
        }
        __shared__ float sm_s[NW_K][BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float s = warp_reduce_sum_rn(__fadd_rn(a0[m], a1[m]));
            if (lane == 0) sm_s[warp][m] = s;
        }
        __syncthreads();
        if (warp == 0 && lane < BM) {
            float total = 0.f;
            #pragma unroll
            for (int w_i = 0; w_i < NW_K; ++w_i) total = __fadd_rn(total, sm_s[w_i][lane]);
            gate_scale[m_base + lane] = sigmoid_rn(total);
        }
    }
}

// Kernel 1 (scalar fallback for arbitrary H).
template <int BM>
__global__ void shared_gu_silu_gate_scalar_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w_gu,
    const bf16* __restrict__ w_gate,
    bf16* __restrict__ inter,
    float* __restrict__ gate_scale,
    int I, int H) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int m_base = blockIdx.y * BM;
    const int bid = blockIdx.x * 4 + warp;

    const bf16* xb = x + (size_t)m_base * H;
    if (bid < I) {
        const bf16* wg = w_gu + (size_t)bid * H;
        const bf16* wu = w_gu + (size_t)(I + bid) * H;
        float g[BM], u[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) { g[m] = 0.f; u[m] = 0.f; }
        for (int k = lane; k < H; k += 32) {
            float wgf = __bfloat162float(wg[k]);
            float wuf = __bfloat162float(wu[k]);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                float xf = __bfloat162float(xb[(size_t)m * H + k]);
                g[m] = __fmaf_rn(wgf, xf, g[m]);
                u[m] = __fmaf_rn(wuf, xf, u[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float sg = warp_reduce_sum_rn(g[m]);
            float su = warp_reduce_sum_rn(u[m]);
            if (lane == 0) {
                inter[(size_t)(m_base + m) * I + bid] = __float2bfloat16_rn(__fmul_rn(silu_rn(sg), su));
            }
        }
    } else if (bid == I) {
        float a[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) a[m] = 0.f;
        for (int k = lane; k < H; k += 32) {
            float wf = __bfloat162float(w_gate[k]);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                a[m] = __fmaf_rn(wf, __bfloat162float(xb[(size_t)m * H + k]), a[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float s = warp_reduce_sum_rn(a[m]);
            if (lane == 0) gate_scale[m_base + m] = sigmoid_rn(s);
        }
    }
}

// Kernel 2 (256-bit warp-per-row): down_proj * gate_scale + optional out_add.
// For I=512: K_vec16=32 -> exactly 1 v8.b32 load per lane! Zero loop, zero SMEM!
template <int BM, int NW>
__global__ void shared_down_gate_add_warp256_kernel(
    const bf16* __restrict__ inter,
    const bf16* __restrict__ w_dn,
    const float* __restrict__ gate_scale,
    const bf16* __restrict__ out_add,
    bf16* __restrict__ out,
    int H, int K_vec16) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int m_base = blockIdx.y * BM;
    const int row = blockIdx.x * NW + warp;
    if (row >= H) return;

    const u32x8* x_v = reinterpret_cast<const u32x8*>(inter) + (size_t)m_base * K_vec16;
    const u32x8* wr = reinterpret_cast<const u32x8*>(w_dn) + (size_t)row * K_vec16;

    float acc0[BM], acc1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) { acc0[m] = 0.f; acc1[m] = 0.f; }

    for (int k = lane; k < K_vec16; k += 32) {
        u32x8 wreg = ld_evf_u8(wr + k);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            u32x8 xreg = ld_nc_u8(x_v + (size_t)m * K_vec16 + k);
            fma8_rn(wreg.lo, xreg.lo, acc0[m], acc1[m]);
            fma8_rn(wreg.hi, xreg.hi, acc0[m], acc1[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        float sum = warp_reduce_sum_rn(__fadd_rn(acc0[m], acc1[m]));
        if (lane == 0) {
            float val = __fmul_rn(sum, gate_scale[m_base + m]);
            if (out_add != nullptr) {
                val = __fadd_rn(__bfloat162float(out_add[(size_t)(m_base + m) * H + row]), val);
            }
            out[(size_t)(m_base + m) * H + row] = __float2bfloat16_rn(val);
        }
    }
}

// Kernel 2 (128-bit fallback for I % 8 == 0).
template <int BM, int NW>
__global__ void shared_down_gate_add_warp128_kernel(
    const bf16* __restrict__ inter,
    const bf16* __restrict__ w_dn,
    const float* __restrict__ gate_scale,
    const bf16* __restrict__ out_add,
    bf16* __restrict__ out,
    int H, int K_vec8) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int m_base = blockIdx.y * BM;
    const int row = blockIdx.x * NW + warp;
    if (row >= H) return;

    const uint4* x_v = reinterpret_cast<const uint4*>(inter) + (size_t)m_base * K_vec8;
    const uint4* wr = reinterpret_cast<const uint4*>(w_dn) + (size_t)row * K_vec8;

    float acc0[BM], acc1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) { acc0[m] = 0.f; acc1[m] = 0.f; }

    for (int k = lane; k < K_vec8; k += 32) {
        uint4 wreg = ld_cs_u4(wr + k);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            uint4 xreg = ld_nc_u4(x_v + (size_t)m * K_vec8 + k);
            fma8_rn(wreg, xreg, acc0[m], acc1[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        float sum = warp_reduce_sum_rn(__fadd_rn(acc0[m], acc1[m]));
        if (lane == 0) {
            float val = __fmul_rn(sum, gate_scale[m_base + m]);
            if (out_add != nullptr) {
                val = __fadd_rn(__bfloat162float(out_add[(size_t)(m_base + m) * H + row]), val);
            }
            out[(size_t)(m_base + m) * H + row] = __float2bfloat16_rn(val);
        }
    }
}

// Kernel 2 (scalar fallback for arbitrary I).
template <int BM, int NW>
__global__ void shared_down_gate_add_scalar_kernel(
    const bf16* __restrict__ inter,
    const bf16* __restrict__ w_dn,
    const float* __restrict__ gate_scale,
    const bf16* __restrict__ out_add,
    bf16* __restrict__ out,
    int H, int I) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int m_base = blockIdx.y * BM;
    const int row = blockIdx.x * NW + warp;
    if (row >= H) return;

    const bf16* xb = inter + (size_t)m_base * I;
    const bf16* wr = w_dn + (size_t)row * I;

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.f;

    for (int k = lane; k < I; k += 32) {
        float wf = __bfloat162float(wr[k]);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            acc[m] = __fmaf_rn(wf, __bfloat162float(xb[(size_t)m * I + k]), acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        float sum = warp_reduce_sum_rn(acc[m]);
        if (lane == 0) {
            float val = __fmul_rn(sum, gate_scale[m_base + m]);
            if (out_add != nullptr) {
                val = __fadd_rn(__bfloat162float(out_add[(size_t)(m_base + m) * H + row]), val);
            }
            out[(size_t)(m_base + m) * H + row] = __float2bfloat16_rn(val);
        }
    }
}

template <int BM>
static inline void launch_shared_k1_chunk(
    int mode, const bf16* x, const bf16* w_gu, const bf16* w_gate,
    bf16* inter, float* gate_scale, int grid_y, int I, int H, cudaStream_t stream) {
    if (mode == 2) {
        dim3 grid(I + 1, grid_y);
        shared_gu_silu_gate_coop256_kernel<BM, 4><<<grid, 128, 0, stream>>>(
            x, w_gu, w_gate, inter, gate_scale, I, H >> 4);
    } else if (mode == 1) {
        dim3 grid(I + 1, grid_y);
        shared_gu_silu_gate_coop128_kernel<BM, 4><<<grid, 128, 0, stream>>>(
            x, w_gu, w_gate, inter, gate_scale, I, H >> 3);
    } else {
        dim3 grid((I + 1 + 3) >> 2, grid_y);
        shared_gu_silu_gate_scalar_kernel<BM><<<grid, 128, 0, stream>>>(
            x, w_gu, w_gate, inter, gate_scale, I, H);
    }
}

template <int BM>
static inline void launch_shared_k2_chunk(
    int mode, const bf16* inter, const bf16* w_dn, const float* gate_scale,
    const bf16* out_add, bf16* out, int grid_y, int H, int I, cudaStream_t stream) {
    if (mode == 2) {
        dim3 grid((H + 3) >> 2, grid_y);
        shared_down_gate_add_warp256_kernel<BM, 4><<<grid, 128, 0, stream>>>(
            inter, w_dn, gate_scale, out_add, out, H, I >> 4);
    } else if (mode == 1) {
        dim3 grid((H + 3) >> 2, grid_y);
        shared_down_gate_add_warp128_kernel<BM, 4><<<grid, 128, 0, stream>>>(
            inter, w_dn, gate_scale, out_add, out, H, I >> 3);
    } else {
        dim3 grid((H + 3) >> 2, grid_y);
        shared_down_gate_add_scalar_kernel<BM, 4><<<grid, 128, 0, stream>>>(
            inter, w_dn, gate_scale, out_add, out, H, I);
    }
}

torch::Tensor fused_shared_expert_bf16_cuda(
    torch::Tensor x,
    torch::Tensor w_gu,
    torch::Tensor w_dn,
    torch::Tensor w_gate,
    c10::optional<torch::Tensor> out_add_opt) {
    TORCH_CHECK(x.is_cuda() && w_gu.is_cuda() && w_dn.is_cuda() && w_gate.is_cuda(),
                "fused_shared_expert_bf16: CUDA tensors required");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w_gu.scalar_type() == torch::kBFloat16 &&
                w_dn.scalar_type() == torch::kBFloat16 && w_gate.scalar_type() == torch::kBFloat16,
                "fused_shared_expert_bf16: expected bfloat16");
    TORCH_CHECK(x.dim() == 2 && w_gu.dim() == 2 && w_dn.dim() == 2 && w_gate.dim() == 2,
                "fused_shared_expert_bf16: expected 2D tensors");
    TORCH_CHECK(x.is_contiguous() && w_gu.is_contiguous() && w_dn.is_contiguous() && w_gate.is_contiguous(),
                "fused_shared_expert_bf16: contiguous tensors required");

    const int64_t M = x.size(0);
    const int64_t H = x.size(1);
    TORCH_CHECK(w_gu.size(1) == H && (w_gu.size(0) & 1) == 0, "w_gu shape mismatch");
    const int64_t I = w_gu.size(0) / 2;
    TORCH_CHECK(w_dn.size(0) == H && w_dn.size(1) == I, "w_dn shape mismatch");
    TORCH_CHECK(w_gate.size(0) == 1 && w_gate.size(1) == H, "w_gate shape mismatch");

    const bf16* addp = nullptr;
    if (out_add_opt.has_value()) {
        const auto& oa = out_add_opt.value();
        TORCH_CHECK(oa.is_cuda() && oa.scalar_type() == torch::kBFloat16 && oa.is_contiguous(),
                    "out_add must be contiguous CUDA bf16");
        TORCH_CHECK(oa.dim() == 2 && oa.size(0) == M && oa.size(1) == H, "out_add shape mismatch");
        addp = reinterpret_cast<const bf16*>(oa.data_ptr());
    }

    auto out = torch::empty({M, H}, x.options());
    if (M == 0) return out;

    auto inter = torch::empty({M, I}, x.options());
    auto gate_scale = torch::empty({M}, x.options().dtype(torch::kFloat32));
    auto stream = at::cuda::getCurrentCUDAStream();

    const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
    const bf16* wgup = reinterpret_cast<const bf16*>(w_gu.data_ptr());
    const bf16* wdnp = reinterpret_cast<const bf16*>(w_dn.data_ptr());
    const bf16* wgp = reinterpret_cast<const bf16*>(w_gate.data_ptr());
    bf16* interp = reinterpret_cast<bf16*>(inter.data_ptr());
    float* gsp = gate_scale.data_ptr<float>();
    bf16* outp = reinterpret_cast<bf16*>(out.data_ptr());

    const bool align32_1 = ((reinterpret_cast<uintptr_t>(xp) & 31u) == 0) &&
                           ((reinterpret_cast<uintptr_t>(wgup) & 31u) == 0) &&
                           ((reinterpret_cast<uintptr_t>(wgp) & 31u) == 0);
    const bool align16_1 = ((reinterpret_cast<uintptr_t>(xp) & 15u) == 0) &&
                           ((reinterpret_cast<uintptr_t>(wgup) & 15u) == 0) &&
                           ((reinterpret_cast<uintptr_t>(wgp) & 15u) == 0);
    const int mode1 = ((H & 15) == 0 && align32_1) ? 2 : (((H & 7) == 0 && align16_1) ? 1 : 0);

    const bool align32_2 = ((reinterpret_cast<uintptr_t>(interp) & 31u) == 0) &&
                           ((reinterpret_cast<uintptr_t>(wdnp) & 31u) == 0);
    const bool align16_2 = ((reinterpret_cast<uintptr_t>(interp) & 15u) == 0) &&
                           ((reinterpret_cast<uintptr_t>(wdnp) & 15u) == 0);
    const int mode2 = ((I & 15) == 0 && align32_2) ? 2 : (((I & 7) == 0 && align16_2) ? 1 : 0);

    // Launch K1 across M in native 1-pass chunks of 8 + tail 1..7
    launch_bm_chunks(M, [&](auto bm_tag, int64_t m_off, int chunks) {
        constexpr int BM = decltype(bm_tag)::value;
        launch_shared_k1_chunk<BM>(mode1, xp + (size_t)m_off * H, wgup, wgp,
                                   interp + (size_t)m_off * I, gsp + m_off,
                                   chunks, (int)I, (int)H, stream);
    });

    // Launch K2 across M in native 1-pass chunks of 8 + tail 1..7
    launch_bm_chunks(M, [&](auto bm_tag, int64_t m_off, int chunks) {
        constexpr int BM = decltype(bm_tag)::value;
        const bf16* add_cur = addp ? (addp + (size_t)m_off * H) : nullptr;
        launch_shared_k2_chunk<BM>(mode2, interp + (size_t)m_off * I, wdnp, gsp + m_off,
                                   add_cur, outp + (size_t)m_off * H,
                                   chunks, (int)H, (int)I, stream);
    });
    return out;
}

// =============================================================================
// 3. FUSED HYPERCONNECTION (exact vLLM Qwen4Exp GatedResidual math)
// =============================================================================

// 3A. Standalone hc_combine (fused_hc_post_mix):
//     out[m, s, h] = res[m, s, h] + eff_block[m, h] * scale[m, s]
//     where eff_block = block_output + sigmoid(shared_gate) * shared (if shared != nullptr)
//           scale[m, s] = 2.0 * sigmoid(injection[m, s] / HC) (or 1.0 if injection == nullptr).
// Vectorized 128-bit uint4 path (H % 8 == 0, 16B-aligned).
__global__ void hc_combine_vec8_kernel(
    const bf16* __restrict__ res,
    const bf16* __restrict__ block_out,
    const bf16* __restrict__ injection,
    const bf16* __restrict__ shared,
    const bf16* __restrict__ shared_gate,
    bf16* __restrict__ out,
    int H_vec8, int HC) {
    const int m = blockIdx.x;
    const int v_idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (v_idx >= H_vec8) return;

    const uint4* blk_v = reinterpret_cast<const uint4*>(block_out) + (size_t)m * H_vec8;
    uint4 bv = ld_nc_u4(blk_v + v_idx);
    const bf162* bp = reinterpret_cast<const bf162*>(&bv);

    float b_f[8];
    if (shared != nullptr) {
        const float sg = sigmoid_rn(__bfloat162float(shared_gate[m]));
        const uint4* sh_v = reinterpret_cast<const uint4*>(shared) + (size_t)m * H_vec8;
        uint4 sv = ld_nc_u4(sh_v + v_idx);
        const bf162* sp = reinterpret_cast<const bf162*>(&sv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 bf = __bfloat1622float2(bp[i]);
            float2 sf = __bfloat1622float2(sp[i]);
            b_f[2 * i]     = __fmaf_rn(sg, sf.x, bf.x);
            b_f[2 * i + 1] = __fmaf_rn(sg, sf.y, bf.y);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 bf = __bfloat1622float2(bp[i]);
            b_f[2 * i]     = bf.x;
            b_f[2 * i + 1] = bf.y;
        }
    }

    const float inv_hc = __fdiv_rn(1.0f, static_cast<float>(HC));
    for (int s = 0; s < HC; ++s) {
        float scale = 1.0f;
        if (injection != nullptr) {
            float inj_f = __bfloat162float(injection[(size_t)m * HC + s]);
            scale = __fmul_rn(2.0f, sigmoid_rn(__fmul_rn(inj_f, inv_hc)));
        }
        const size_t stream_off = ((size_t)m * HC + s) * H_vec8 + v_idx;
        const uint4 rv = ld_cs_u4(reinterpret_cast<const uint4*>(res) + stream_off);
        const bf162* rp = reinterpret_cast<const bf162*>(&rv);

        uint4 ov;
        bf162* op = reinterpret_cast<bf162*>(&ov);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 rf = __bfloat1622float2(rp[i]);
            float o0 = __fmaf_rn(b_f[2 * i], scale, rf.x);
            float o1 = __fmaf_rn(b_f[2 * i + 1], scale, rf.y);
            op[i] = __halves2bfloat162(__float2bfloat16_rn(o0), __float2bfloat16_rn(o1));
        }
        reinterpret_cast<uint4*>(out)[stream_off] = ov;
    }
}

__global__ void hc_combine_scalar_kernel(
    const bf16* __restrict__ res,
    const bf16* __restrict__ block_out,
    const bf16* __restrict__ injection,
    const bf16* __restrict__ shared,
    const bf16* __restrict__ shared_gate,
    bf16* __restrict__ out,
    int H, int HC) {
    const int m = blockIdx.x;
    const int h = blockIdx.y * blockDim.x + threadIdx.x;
    if (h >= H) return;

    float b = __bfloat162float(block_out[(size_t)m * H + h]);
    if (shared != nullptr) {
        float sg = sigmoid_rn(__bfloat162float(shared_gate[m]));
        b = __fmaf_rn(sg, __bfloat162float(shared[(size_t)m * H + h]), b);
    }
    const float inv_hc = __fdiv_rn(1.0f, static_cast<float>(HC));
    for (int s = 0; s < HC; ++s) {
        float scale = 1.0f;
        if (injection != nullptr) {
            float inj_f = __bfloat162float(injection[(size_t)m * HC + s]);
            scale = __fmul_rn(2.0f, sigmoid_rn(__fmul_rn(inj_f, inv_hc)));
        }
        const size_t idx = ((size_t)m * HC + s) * H + h;
        float r = __bfloat162float(res[idx]);
        out[idx] = __float2bfloat16_rn(__fmaf_rn(b, scale, r));
    }
}

// 3B. Fused hc_combine + GroupedGemmaRMSNorm (or GroupedGemmaRMSNorm alone if block_out == nullptr).
// Fast single-pass register-resident 128-bit path for H <= 2048, H % 8 == 0 (covers Qwen4 H=2048!).
// 1 block of 256 threads (8 warps) per (token m, stream s) -> 100% batch-invariant.
__global__ void hc_combine_norm_fast2048_kernel(
    const bf16* __restrict__ res,
    const bf16* __restrict__ block_out,    // nullptr -> pure GroupedGemmaRMSNorm
    const bf16* __restrict__ injection,
    const bf16* __restrict__ shared,
    const bf16* __restrict__ shared_gate,
    const bf16* __restrict__ norm_w,
    bf16* __restrict__ new_hidden,         // nullptr when block_out == nullptr
    bf16* __restrict__ xn,
    int H_vec8, int HC, bool w_shared, float eps) {
    const int pid = blockIdx.x;
    const int m = pid / HC;
    const int s = pid % HC;
    const int tid = threadIdx.x;  // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int H = H_vec8 * 8;

    float x_f[8];
    float local_sq = 0.f;

    if (tid < H_vec8) {
        const size_t stream_off = ((size_t)m * HC + s) * H_vec8 + tid;
        const uint4 rv = ld_cs_u4(reinterpret_cast<const uint4*>(res) + stream_off);
        const bf162* rp = reinterpret_cast<const bf162*>(&rv);

        if (block_out != nullptr) {
            const uint4 bv = ld_nc_u4(reinterpret_cast<const uint4*>(block_out) + (size_t)m * H_vec8 + tid);
            const bf162* bp = reinterpret_cast<const bf162*>(&bv);

            float scale = 1.0f;
            if (injection != nullptr) {
                float inj_f = __bfloat162float(injection[(size_t)m * HC + s]);
                scale = __fmul_rn(2.0f, sigmoid_rn(__fdiv_rn(inj_f, static_cast<float>(HC))));
            }

            uint4 ov;
            bf162* op = reinterpret_cast<bf162*>(&ov);
            if (shared != nullptr) {
                const float sg = sigmoid_rn(__bfloat162float(shared_gate[m]));
                const uint4 sv = ld_nc_u4(reinterpret_cast<const uint4*>(shared) + (size_t)m * H_vec8 + tid);
                const bf162* sp = reinterpret_cast<const bf162*>(&sv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 rf = __bfloat1622float2(rp[i]);
                    float2 bf = __bfloat1622float2(bp[i]);
                    float2 sf = __bfloat1622float2(sp[i]);
                    float b0 = __fmaf_rn(sg, sf.x, bf.x);
                    float b1 = __fmaf_rn(sg, sf.y, bf.y);
                    bf16 c0 = __float2bfloat16_rn(__fmaf_rn(b0, scale, rf.x));
                    bf16 c1 = __float2bfloat16_rn(__fmaf_rn(b1, scale, rf.y));
                    op[i] = __halves2bfloat162(c0, c1);
                    // Match vLLM _hc_combine_norm_kernel: round combine output to bf16 before norm.
                    x_f[2 * i]     = __bfloat162float(c0);
                    x_f[2 * i + 1] = __bfloat162float(c1);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 rf = __bfloat1622float2(rp[i]);
                    float2 bf = __bfloat1622float2(bp[i]);
                    bf16 c0 = __float2bfloat16_rn(__fmaf_rn(bf.x, scale, rf.x));
                    bf16 c1 = __float2bfloat16_rn(__fmaf_rn(bf.y, scale, rf.y));
                    op[i] = __halves2bfloat162(c0, c1);
                    x_f[2 * i]     = __bfloat162float(c0);
                    x_f[2 * i + 1] = __bfloat162float(c1);
                }
            }
            reinterpret_cast<uint4*>(new_hidden)[stream_off] = ov;
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 rf = __bfloat1622float2(rp[i]);
                x_f[2 * i]     = rf.x;
                x_f[2 * i + 1] = rf.y;
            }
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            local_sq = __fmaf_rn(x_f[j], x_f[j], local_sq);
        }
    }

    float wsum = warp_reduce_sum_rn(local_sq);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = wsum;
    __syncthreads();

    __shared__ float s_rrms;
    if (tid == 0) {
        float total = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) total = __fadd_rn(total, s_w[i]);
        s_rrms = rsqrtf(__fadd_rn(__fdiv_rn(total, static_cast<float>(H)), eps));
    }
    __syncthreads();
    const float rrms = s_rrms;

    if (tid < H_vec8) {
        const size_t w_off = (w_shared ? 0 : (size_t)s * H_vec8) + tid;
        const uint4 wv = ld_nc_u4(reinterpret_cast<const uint4*>(norm_w) + w_off);
        const bf162* wp = reinterpret_cast<const bf162*>(&wv);

        uint4 yv;
        bf162* yp = reinterpret_cast<bf162*>(&yv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 wf = __bfloat1622float2(wp[i]);
            float y0 = __fmul_rn(x_f[2 * i], rrms);
            float y1 = __fmul_rn(x_f[2 * i + 1], rrms);
            // Gemma (1 + w) affine: y + y * w
            y0 = __fmaf_rn(y0, wf.x, y0);
            y1 = __fmaf_rn(y1, wf.y, y1);
            yp[i] = __halves2bfloat162(__float2bfloat16_rn(y0), __float2bfloat16_rn(y1));
        }
        const size_t stream_off = ((size_t)m * HC + s) * H_vec8 + tid;
        reinterpret_cast<uint4*>(xn)[stream_off] = yv;
    }
}

// General fallback for H > 2048 or H % 8 != 0.
__global__ void hc_combine_norm_general_kernel(
    const bf16* __restrict__ res,
    const bf16* __restrict__ block_out,
    const bf16* __restrict__ injection,
    const bf16* __restrict__ shared,
    const bf16* __restrict__ shared_gate,
    const bf16* __restrict__ norm_w,
    bf16* __restrict__ new_hidden,
    bf16* __restrict__ xn,
    int H, int HC, bool w_shared, float eps) {
    const int pid = blockIdx.x;
    const int m = pid / HC;
    const int s = pid % HC;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t base = ((size_t)m * HC + s) * H;

    float scale = 1.0f;
    if (block_out != nullptr && injection != nullptr) {
        scale = __fmul_rn(2.0f, sigmoid_rn(__fdiv_rn(__bfloat162float(injection[(size_t)m * HC + s]), static_cast<float>(HC))));
    }
    const float sg = (block_out != nullptr && shared != nullptr) ? sigmoid_rn(__bfloat162float(shared_gate[m])) : 0.f;

    float local_sq = 0.f;
    for (int h = tid; h < H; h += 256) {
        float xv;
        if (block_out != nullptr) {
            float r = __bfloat162float(res[base + h]);
            float b = __bfloat162float(block_out[(size_t)m * H + h]);
            if (shared != nullptr) {
                b = __fmaf_rn(sg, __bfloat162float(shared[(size_t)m * H + h]), b);
            }
            bf16 c = __float2bfloat16_rn(__fmaf_rn(b, scale, r));
            new_hidden[base + h] = c;
            xv = __bfloat162float(c);
        } else {
            xv = __bfloat162float(res[base + h]);
        }
        local_sq = __fmaf_rn(xv, xv, local_sq);
    }

    float wsum = warp_reduce_sum_rn(local_sq);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = wsum;
    __syncthreads();

    __shared__ float s_rrms;
    if (tid == 0) {
        float total = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) total = __fadd_rn(total, s_w[i]);
        s_rrms = rsqrtf(__fadd_rn(__fdiv_rn(total, static_cast<float>(H)), eps));
    }
    __syncthreads();
    const float rrms = s_rrms;

    const bf16* src = (block_out != nullptr) ? (new_hidden + base) : (res + base);
    const bf16* wp = norm_w + (w_shared ? 0 : (size_t)s * H);
    for (int h = tid; h < H; h += 256) {
        float y = __fmul_rn(__bfloat162float(src[h]), rrms);
        y = __fmaf_rn(y, __bfloat162float(wp[h]), y);
        xn[base + h] = __float2bfloat16_rn(y);
    }
}

// 3C. Fused HC down_proj/HC + SiLU + optional block_inject (256-bit coop-K, NW_K=8).
// Supports either merged w_down_inject (w_inject = w_down + R*D) or separate (w_down, w_inject),
// or no inject (w_inject == nullptr, grid.x = R).
template <int BM, int NW_K>
__global__ void hc_down_silu_inject_coop256_kernel(
    const bf16* __restrict__ xn,
    const bf16* __restrict__ w_down,
    const bf16* __restrict__ w_inject,
    bf16* __restrict__ lowrank,
    bf16* __restrict__ injection,
    int R, int HC, int D_vec16) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int m_base = blockIdx.y * BM;
    const int row = blockIdx.x;

    const u32x8* x_v = reinterpret_cast<const u32x8*>(xn) + (size_t)m_base * D_vec16;
    const u32x8* wr = (row < R)
        ? (reinterpret_cast<const u32x8*>(w_down) + (size_t)row * D_vec16)
        : (reinterpret_cast<const u32x8*>(w_inject) + (size_t)(row - R) * D_vec16);

    float acc0[BM], acc1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) { acc0[m] = 0.f; acc1[m] = 0.f; }

    constexpr int STRIDE = NW_K * 32;
    for (int k = tid; k < D_vec16; k += STRIDE) {
        u32x8 wreg = ld_evf_u8(wr + k);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            u32x8 xreg = ld_nc_u8(x_v + (size_t)m * D_vec16 + k);
            fma8_rn(wreg.lo, xreg.lo, acc0[m], acc1[m]);
            fma8_rn(wreg.hi, xreg.hi, acc0[m], acc1[m]);
        }
    }

    __shared__ float smem[NW_K][BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        float s = warp_reduce_sum_rn(__fadd_rn(acc0[m], acc1[m]));
        if (lane == 0) smem[warp][m] = s;
    }
    __syncthreads();

    if (warp == 0 && lane < BM) {
        float total = 0.f;
        #pragma unroll
        for (int w_i = 0; w_i < NW_K; ++w_i) total = __fadd_rn(total, smem[w_i][lane]);
        if (row < R) {
            float v = __fdiv_rn(total, static_cast<float>(HC));
            lowrank[(size_t)(m_base + lane) * R + row] = __float2bfloat16_rn(silu_rn(v));
        } else {
            injection[(size_t)(m_base + lane) * HC + (row - R)] = __float2bfloat16_rn(total);
        }
    }
}

template <int BM, int NW_K>
__global__ void hc_down_silu_inject_coop128_kernel(
    const bf16* __restrict__ xn,
    const bf16* __restrict__ w_down,
    const bf16* __restrict__ w_inject,
    bf16* __restrict__ lowrank,
    bf16* __restrict__ injection,
    int R, int HC, int D_vec8) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int m_base = blockIdx.y * BM;
    const int row = blockIdx.x;

    const uint4* x_v = reinterpret_cast<const uint4*>(xn) + (size_t)m_base * D_vec8;
    const uint4* wr = (row < R)
        ? (reinterpret_cast<const uint4*>(w_down) + (size_t)row * D_vec8)
        : (reinterpret_cast<const uint4*>(w_inject) + (size_t)(row - R) * D_vec8);

    float acc0[BM], acc1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) { acc0[m] = 0.f; acc1[m] = 0.f; }

    constexpr int STRIDE = NW_K * 32;
    for (int k = tid; k < D_vec8; k += STRIDE) {
        uint4 wreg = ld_cs_u4(wr + k);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            uint4 xreg = ld_nc_u4(x_v + (size_t)m * D_vec8 + k);
            fma8_rn(wreg, xreg, acc0[m], acc1[m]);
        }
    }

    __shared__ float smem[NW_K][BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        float s = warp_reduce_sum_rn(__fadd_rn(acc0[m], acc1[m]));
        if (lane == 0) smem[warp][m] = s;
    }
    __syncthreads();

    if (warp == 0 && lane < BM) {
        float total = 0.f;
        #pragma unroll
        for (int w_i = 0; w_i < NW_K; ++w_i) total = __fadd_rn(total, smem[w_i][lane]);
        if (row < R) {
            float v = __fdiv_rn(total, static_cast<float>(HC));
            lowrank[(size_t)(m_base + lane) * R + row] = __float2bfloat16_rn(silu_rn(v));
        } else {
            injection[(size_t)(m_base + lane) * HC + (row - R)] = __float2bfloat16_rn(total);
        }
    }
}

template <int BM>
__global__ void hc_down_silu_inject_scalar_kernel(
    const bf16* __restrict__ xn,
    const bf16* __restrict__ w_down,
    const bf16* __restrict__ w_inject,
    bf16* __restrict__ lowrank,
    bf16* __restrict__ injection,
    int R, int HC, int D, int total_rows) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int m_base = blockIdx.y * BM;
    const int row = blockIdx.x * 4 + warp;
    if (row >= total_rows) return;

    const bf16* xb = xn + (size_t)m_base * D;
    const bf16* wr = (row < R) ? (w_down + (size_t)row * D) : (w_inject + (size_t)(row - R) * D);

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.f;
    for (int k = lane; k < D; k += 32) {
        float wf = __bfloat162float(wr[k]);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            acc[m] = __fmaf_rn(wf, __bfloat162float(xb[(size_t)m * D + k]), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        float s = warp_reduce_sum_rn(acc[m]);
        if (lane == 0) {
            if (row < R) {
                float v = __fdiv_rn(s, static_cast<float>(HC));
                lowrank[(size_t)(m_base + m) * R + row] = __float2bfloat16_rn(silu_rn(v));
            } else {
                injection[(size_t)(m_base + m) * HC + (row - R)] = __float2bfloat16_rn(s);
            }
        }
    }
}

// 3D. Fused HC up_proj + sigmoid + gated mean over HC streams!
// Fast 256-bit half-warp kernel for R == 256 (R_vec16 == 16):
//   Each half-warp (16 threads) owns 1 output feature h in [0, H) across all HC streams.
//   lowrank[BM][256] (<= 4 KB at BM=8) is staged once into SMEM so all 8 half-warps share it
//   with zero register bloat even at BM=8!
template <int BM, int NW>
__global__ void hc_up_gate_mix_hw256_r256_kernel(
    const bf16* __restrict__ lowrank,
    const bf16* __restrict__ xn,
    const bf16* __restrict__ w_up,
    bf16* __restrict__ block_input,
    int H, int HC) {
    const int tid = threadIdx.x;
    const int hw_id = tid >> 4;    // 0 .. 2*NW - 1
    const int hlane = tid & 15;    // 0 .. 15
    const int m_base = blockIdx.y * BM;
    const int h = blockIdx.x * (2 * NW) + hw_id;

    const u32x8* lr_v = reinterpret_cast<const u32x8*>(lowrank) + (size_t)m_base * 16;
    __shared__ u32x8 s_lr[BM][16];
    #pragma unroll
    for (int idx = tid; idx < BM * 16; idx += NW * 32) {
        const int tm = idx >> 4;
        const int tk = idx & 15;
        s_lr[tm][tk] = ld_nc_u8(lr_v + (size_t)tm * 16 + tk);
    }
    __syncthreads();

    if (h >= H) return;

    const u32x8* w_v = reinterpret_cast<const u32x8*>(w_up);

    float mixed[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) mixed[m] = 0.f;

    const int D = HC * H;
    for (int s = 0; s < HC; ++s) {
        const size_t row = (size_t)s * H + h;
        u32x8 wreg = ld_evf_u8(w_v + row * 16 + hlane);

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            u32x8 xreg = s_lr[m][hlane];
            float acc0 = 0.f, acc1 = 0.f;
            fma8_rn(wreg.lo, xreg.lo, acc0, acc1);
            fma8_rn(wreg.hi, xreg.hi, acc0, acc1);
            float g = half_warp_reduce_sum_rn(__fadd_rn(acc0, acc1));
            if (hlane == 0) {
                float sig = sigmoid_rn(g);
                float xval = __bfloat162float(xn[(size_t)(m_base + m) * D + row]);
                mixed[m] = __fmaf_rn(sig, xval, mixed[m]);
            }
        }
    }

    if (hlane == 0) {
        const float inv_hc = __fdiv_rn(1.0f, static_cast<float>(HC));
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            block_input[(size_t)(m_base + m) * H + h] =
                __float2bfloat16_rn(__fmul_rn(mixed[m], inv_hc));
        }
    }
}

// General 256-bit half-warp path for any R % 16 == 0 (R != 256).
template <int BM, int NW>
__global__ void hc_up_gate_mix_hw256_gen_kernel(
    const bf16* __restrict__ lowrank,
    const bf16* __restrict__ xn,
    const bf16* __restrict__ w_up,
    bf16* __restrict__ block_input,
    int H, int HC, int R_vec16) {
    const int tid = threadIdx.x;
    const int hw_id = tid >> 4;
    const int hlane = tid & 15;
    const int m_base = blockIdx.y * BM;
    const int h = blockIdx.x * (2 * NW) + hw_id;
    if (h >= H) return;

    const u32x8* lr_v = reinterpret_cast<const u32x8*>(lowrank) + (size_t)m_base * R_vec16;
    const u32x8* w_v = reinterpret_cast<const u32x8*>(w_up);

    float mixed[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) mixed[m] = 0.f;

    const int D = HC * H;
    for (int s = 0; s < HC; ++s) {
        const size_t row = (size_t)s * H + h;
        const u32x8* wr = w_v + row * R_vec16;
        float acc0[BM], acc1[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) { acc0[m] = 0.f; acc1[m] = 0.f; }
        for (int k = hlane; k < R_vec16; k += 16) {
            u32x8 wreg = ld_evf_u8(wr + k);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                u32x8 xr = ld_nc_u8(lr_v + (size_t)m * R_vec16 + k);
                fma8_rn(wreg.lo, xr.lo, acc0[m], acc1[m]);
                fma8_rn(wreg.hi, xr.hi, acc0[m], acc1[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float g = half_warp_reduce_sum_rn(__fadd_rn(acc0[m], acc1[m]));
            if (hlane == 0) {
                float sig = sigmoid_rn(g);
                float xval = __bfloat162float(xn[(size_t)(m_base + m) * D + row]);
                mixed[m] = __fmaf_rn(sig, xval, mixed[m]);
            }
        }
    }

    if (hlane == 0) {
        const float inv_hc = __fdiv_rn(1.0f, static_cast<float>(HC));
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            block_input[(size_t)(m_base + m) * H + h] =
                __float2bfloat16_rn(__fmul_rn(mixed[m], inv_hc));
        }
    }
}

// Scalar fallback for arbitrary R.
template <int BM, int NW>
__global__ void hc_up_gate_mix_scalar_kernel(
    const bf16* __restrict__ lowrank,
    const bf16* __restrict__ xn,
    const bf16* __restrict__ w_up,
    bf16* __restrict__ block_input,
    int H, int HC, int R) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int m_base = blockIdx.y * BM;
    const int h = blockIdx.x * NW + warp;
    if (h >= H) return;

    const bf16* lrb = lowrank + (size_t)m_base * R;
    float mixed[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) mixed[m] = 0.f;

    const int D = HC * H;
    for (int s = 0; s < HC; ++s) {
        const size_t row = (size_t)s * H + h;
        const bf16* wr = w_up + row * R;
        float acc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] = 0.f;
        for (int k = lane; k < R; k += 32) {
            float wf = __bfloat162float(wr[k]);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                acc[m] = __fmaf_rn(wf, __bfloat162float(lrb[(size_t)m * R + k]), acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float g = warp_reduce_sum_rn(acc[m]);
            if (lane == 0) {
                float sig = sigmoid_rn(g);
                float xval = __bfloat162float(xn[(size_t)(m_base + m) * D + row]);
                mixed[m] = __fmaf_rn(sig, xval, mixed[m]);
            }
        }
    }

    if (lane == 0) {
        const float inv_hc = __fdiv_rn(1.0f, static_cast<float>(HC));
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            block_input[(size_t)(m_base + m) * H + h] =
                __float2bfloat16_rn(__fmul_rn(mixed[m], inv_hc));
        }
    }
}

// Launchers for HC Stage 2 & Stage 3
template <int BM>
static inline void launch_hc_down_chunk(
    int mode, const bf16* xn, const bf16* w_down, const bf16* w_inject,
    bf16* lowrank, bf16* injection, int grid_y, int R, int HC, int D, int total_rows,
    cudaStream_t stream) {
    if (mode == 2) {
        dim3 grid(total_rows, grid_y);
        hc_down_silu_inject_coop256_kernel<BM, 8><<<grid, 256, 0, stream>>>(
            xn, w_down, w_inject, lowrank, injection, R, HC, D >> 4);
    } else if (mode == 1) {
        dim3 grid(total_rows, grid_y);
        hc_down_silu_inject_coop128_kernel<BM, 8><<<grid, 256, 0, stream>>>(
            xn, w_down, w_inject, lowrank, injection, R, HC, D >> 3);
    } else {
        dim3 grid((total_rows + 3) >> 2, grid_y);
        hc_down_silu_inject_scalar_kernel<BM><<<grid, 128, 0, stream>>>(
            xn, w_down, w_inject, lowrank, injection, R, HC, D, total_rows);
    }
}

template <int BM>
static inline void launch_hc_up_chunk(
    int mode, const bf16* lowrank, const bf16* xn, const bf16* w_up, bf16* block_input,
    int grid_y, int H, int HC, int R, cudaStream_t stream) {
    if (mode == 2) {
        // R == 256 fast path, 4 warps = 8 half-warps/block -> 8 features/block
        dim3 grid((H + 7) >> 3, grid_y);
        hc_up_gate_mix_hw256_r256_kernel<BM, 4><<<grid, 128, 0, stream>>>(
            lowrank, xn, w_up, block_input, H, HC);
    } else if (mode == 1) {
        dim3 grid((H + 7) >> 3, grid_y);
        hc_up_gate_mix_hw256_gen_kernel<BM, 4><<<grid, 128, 0, stream>>>(
            lowrank, xn, w_up, block_input, H, HC, R >> 4);
    } else {
        dim3 grid((H + 3) >> 2, grid_y);
        hc_up_gate_mix_scalar_kernel<BM, 4><<<grid, 128, 0, stream>>>(
            lowrank, xn, w_up, block_input, H, HC, R);
    }
}

torch::Tensor fused_hc_post_mix_cuda(
    torch::Tensor hidden_states,
    torch::Tensor block_output,
    c10::optional<torch::Tensor> injection_opt,
    int64_t hc_count,
    c10::optional<torch::Tensor> shared_opt,
    c10::optional<torch::Tensor> shared_gate_opt) {
    TORCH_CHECK(hidden_states.is_cuda() && block_output.is_cuda(), "CUDA tensors required");
    TORCH_CHECK(hidden_states.scalar_type() == torch::kBFloat16 && block_output.scalar_type() == torch::kBFloat16,
                "expected bfloat16");
    TORCH_CHECK(hidden_states.dim() == 2 && block_output.dim() == 2 &&
                hidden_states.is_contiguous() && block_output.is_contiguous(),
                "expected contiguous 2D tensors");
    const int64_t M = hidden_states.size(0);
    const int64_t D = hidden_states.size(1);
    TORCH_CHECK(hc_count >= 1 && (D % hc_count) == 0, "D must be divisible by hc_count");
    const int64_t H = D / hc_count;
    TORCH_CHECK(block_output.size(0) == M && block_output.size(1) == H, "block_output shape mismatch");

    const bf16* injp = nullptr;
    if (injection_opt.has_value()) {
        const auto& inj = injection_opt.value();
        TORCH_CHECK(inj.is_cuda() && inj.scalar_type() == torch::kBFloat16 && inj.is_contiguous() &&
                    inj.dim() == 2 && inj.size(0) == M && inj.size(1) == hc_count,
                    "injection shape/dtype mismatch");
        injp = reinterpret_cast<const bf16*>(inj.data_ptr());
    }

    const bf16* shp = nullptr;
    const bf16* sgp = nullptr;
    if (shared_opt.has_value()) {
        TORCH_CHECK(shared_gate_opt.has_value(), "shared_gate required when shared is provided");
        const auto& sh = shared_opt.value();
        const auto& sg = shared_gate_opt.value();
        TORCH_CHECK(sh.is_cuda() && sh.scalar_type() == torch::kBFloat16 && sh.is_contiguous() &&
                    sh.dim() == 2 && sh.size(0) == M && sh.size(1) == H, "shared mismatch");
        TORCH_CHECK(sg.is_cuda() && sg.scalar_type() == torch::kBFloat16 && sg.is_contiguous() &&
                    sg.numel() == M, "shared_gate mismatch");
        shp = reinterpret_cast<const bf16*>(sh.data_ptr());
        sgp = reinterpret_cast<const bf16*>(sg.data_ptr());
    }

    auto out = torch::empty_like(hidden_states);
    if (M == 0) return out;

    auto stream = at::cuda::getCurrentCUDAStream();
    const bf16* resp = reinterpret_cast<const bf16*>(hidden_states.data_ptr());
    const bf16* blkp = reinterpret_cast<const bf16*>(block_output.data_ptr());
    bf16* outp = reinterpret_cast<bf16*>(out.data_ptr());

    const bool align16 = ((reinterpret_cast<uintptr_t>(resp) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(blkp) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(outp) & 15u) == 0) &&
                         (!shp || ((reinterpret_cast<uintptr_t>(shp) & 15u) == 0));

    if ((H & 7) == 0 && align16) {
        const int H_vec8 = (int)(H >> 3);
        dim3 grid((unsigned int)M, (unsigned int)((H_vec8 + 63) / 64));
        hc_combine_vec8_kernel<<<grid, 64, 0, stream>>>(
            resp, blkp, injp, shp, sgp, outp, H_vec8, (int)hc_count);
    } else {
        dim3 grid((unsigned int)M, (unsigned int)((H + 255) / 256));
        hc_combine_scalar_kernel<<<grid, 256, 0, stream>>>(
            resp, blkp, injp, shp, sgp, outp, (int)H, (int)hc_count);
    }
    return out;
}

static void launch_hc_down_and_up(
    const bf16* xnp, const bf16* wdp, const bf16* wip, const bf16* wup,
    bf16* lrp, bf16* injp, bf16* bip,
    int64_t M, int64_t H, int64_t HC, int64_t R, int64_t D, cudaStream_t stream) {
    const int total_rows = (int)(R + (wip != nullptr ? HC : 0));

    const bool align32_d = ((reinterpret_cast<uintptr_t>(xnp) & 31u) == 0) &&
                           ((reinterpret_cast<uintptr_t>(wdp) & 31u) == 0) &&
                           (!wip || ((reinterpret_cast<uintptr_t>(wip) & 31u) == 0));
    const bool align16_d = ((reinterpret_cast<uintptr_t>(xnp) & 15u) == 0) &&
                           ((reinterpret_cast<uintptr_t>(wdp) & 15u) == 0) &&
                           (!wip || ((reinterpret_cast<uintptr_t>(wip) & 15u) == 0));
    const int mode_d = ((D & 15) == 0 && align32_d) ? 2 : (((D & 7) == 0 && align16_d) ? 1 : 0);

    const bool align32_u = ((reinterpret_cast<uintptr_t>(lrp) & 31u) == 0) &&
                           ((reinterpret_cast<uintptr_t>(wup) & 31u) == 0);
    const int mode_u = (R == 256 && align32_u) ? 2 : (((R & 15) == 0 && align32_u) ? 1 : 0);

    launch_bm_chunks(M, [&](auto bm_tag, int64_t m_off, int chunks) {
        constexpr int BM = decltype(bm_tag)::value;
        const bf16* xn_c = xnp + (size_t)m_off * D;
        bf16* lr_c = lrp + (size_t)m_off * R;
        bf16* inj_c = injp ? (injp + (size_t)m_off * HC) : nullptr;
        launch_hc_down_chunk<BM>(mode_d, xn_c, wdp, wip, lr_c, inj_c,
                                 chunks, (int)R, (int)HC, (int)D, total_rows, stream);
    });

    launch_bm_chunks(M, [&](auto bm_tag, int64_t m_off, int chunks) {
        constexpr int BM = decltype(bm_tag)::value;
        const bf16* lr_c = lrp + (size_t)m_off * R;
        const bf16* xn_c = xnp + (size_t)m_off * D;
        bf16* bi_c = bip + (size_t)m_off * H;
        launch_hc_up_chunk<BM>(mode_u, lr_c, xn_c, wup, bi_c,
                               chunks, (int)H, (int)HC, (int)R, stream);
    });
}

std::tuple<torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>>
fused_hc_combine_and_mix_cuda(
    torch::Tensor hidden_states,
    c10::optional<torch::Tensor> prev_block_output_opt,
    c10::optional<torch::Tensor> prev_injection_opt,
    torch::Tensor norm_weight,
    torch::Tensor w_down,
    torch::Tensor w_up,
    c10::optional<torch::Tensor> w_inject_opt,
    int64_t hc_lowrank,
    int64_t hc_count,
    double eps,
    c10::optional<torch::Tensor> shared_opt,
    c10::optional<torch::Tensor> shared_gate_opt) {
    TORCH_CHECK(hidden_states.is_cuda() && norm_weight.is_cuda() && w_down.is_cuda() && w_up.is_cuda(),
                "fused_hc: CUDA tensors required");
    TORCH_CHECK(hidden_states.scalar_type() == torch::kBFloat16 &&
                norm_weight.scalar_type() == torch::kBFloat16 &&
                w_down.scalar_type() == torch::kBFloat16 &&
                w_up.scalar_type() == torch::kBFloat16,
                "fused_hc: expected bfloat16");
    TORCH_CHECK(hidden_states.dim() == 2 && hidden_states.is_contiguous() &&
                norm_weight.is_contiguous() && w_down.dim() == 2 && w_down.is_contiguous() &&
                w_up.dim() == 2 && w_up.is_contiguous(),
                "fused_hc: contiguous tensors required");

    const int64_t M = hidden_states.size(0);
    const int64_t D = hidden_states.size(1);
    TORCH_CHECK(hc_count >= 1 && (D % hc_count) == 0, "D must be divisible by hc_count");
    const int64_t H = D / hc_count;
    const int64_t R = hc_lowrank;
    TORCH_CHECK(R >= 1 && w_down.size(1) == D && w_down.size(0) >= R, "w_down shape mismatch");
    TORCH_CHECK(w_up.size(0) == D && w_up.size(1) == R, "w_up shape mismatch");
    TORCH_CHECK(norm_weight.numel() == D || norm_weight.numel() == H, "norm_weight size mismatch");
    const bool w_shared = (norm_weight.numel() == H);

    // Determine w_inject pointer: explicit tensor OR tail rows [R..R+HC-1] of merged w_down!
    const bf16* wdp = reinterpret_cast<const bf16*>(w_down.data_ptr());
    const bf16* wip = nullptr;
    if (w_inject_opt.has_value()) {
        const auto& wi = w_inject_opt.value();
        TORCH_CHECK(wi.is_cuda() && wi.scalar_type() == torch::kBFloat16 && wi.is_contiguous() &&
                    wi.dim() == 2 && wi.size(0) == hc_count && wi.size(1) == D,
                    "w_inject shape mismatch");
        wip = reinterpret_cast<const bf16*>(wi.data_ptr());
    } else if (w_down.size(0) >= R + hc_count) {
        wip = wdp + (size_t)R * D;
    }

    const bf16* blkp = nullptr;
    const bf16* pinjp = nullptr;
    const bf16* shp = nullptr;
    const bf16* sgp = nullptr;
    if (prev_block_output_opt.has_value()) {
        const auto& bo = prev_block_output_opt.value();
        TORCH_CHECK(bo.is_cuda() && bo.scalar_type() == torch::kBFloat16 && bo.is_contiguous() &&
                    bo.dim() == 2 && bo.size(0) == M && bo.size(1) == H,
                    "prev_block_output mismatch");
        blkp = reinterpret_cast<const bf16*>(bo.data_ptr());
        if (prev_injection_opt.has_value()) {
            const auto& pi = prev_injection_opt.value();
            TORCH_CHECK(pi.is_cuda() && pi.scalar_type() == torch::kBFloat16 && pi.is_contiguous() &&
                        pi.dim() == 2 && pi.size(0) == M && pi.size(1) == hc_count,
                        "prev_injection mismatch");
            pinjp = reinterpret_cast<const bf16*>(pi.data_ptr());
        }
        if (shared_opt.has_value()) {
            TORCH_CHECK(shared_gate_opt.has_value(), "shared_gate required when shared is provided");
            const auto& sh = shared_opt.value();
            const auto& sg = shared_gate_opt.value();
            TORCH_CHECK(sh.is_cuda() && sh.scalar_type() == torch::kBFloat16 && sh.is_contiguous() &&
                        sh.dim() == 2 && sh.size(0) == M && sh.size(1) == H, "shared mismatch");
            TORCH_CHECK(sg.is_cuda() && sg.scalar_type() == torch::kBFloat16 && sg.is_contiguous() &&
                        sg.numel() == M, "shared_gate mismatch");
            shp = reinterpret_cast<const bf16*>(sh.data_ptr());
            sgp = reinterpret_cast<const bf16*>(sg.data_ptr());
        }
    }

    torch::Tensor new_hidden = blkp ? torch::empty_like(hidden_states) : hidden_states;
    torch::Tensor block_input = torch::empty({M, H}, hidden_states.options());
    c10::optional<torch::Tensor> injection_out = c10::nullopt;
    bf16* inj_out_p = nullptr;
    if (wip != nullptr) {
        auto inj_t = torch::empty({M, hc_count}, hidden_states.options());
        inj_out_p = reinterpret_cast<bf16*>(inj_t.data_ptr());
        injection_out = inj_t;
    }

    if (M == 0) {
        return {new_hidden, block_input, injection_out};
    }

    auto xn = torch::empty({M, D}, hidden_states.options());
    auto lowrank = torch::empty({M, R}, hidden_states.options());
    auto stream = at::cuda::getCurrentCUDAStream();

    const bf16* resp = reinterpret_cast<const bf16*>(hidden_states.data_ptr());
    const bf16* nwp = reinterpret_cast<const bf16*>(norm_weight.data_ptr());
    bf16* nhp = blkp ? reinterpret_cast<bf16*>(new_hidden.data_ptr()) : nullptr;
    bf16* xnp = reinterpret_cast<bf16*>(xn.data_ptr());

    // Kernel 1: Combine (optional) + GroupedGemmaRMSNorm
    const bool align16_n = ((reinterpret_cast<uintptr_t>(resp) & 15u) == 0) &&
                           ((reinterpret_cast<uintptr_t>(nwp) & 15u) == 0) &&
                           ((reinterpret_cast<uintptr_t>(xnp) & 15u) == 0) &&
                           (!blkp || (((reinterpret_cast<uintptr_t>(blkp) & 15u) == 0) &&
                                      ((reinterpret_cast<uintptr_t>(nhp) & 15u) == 0))) &&
                           (!shp || ((reinterpret_cast<uintptr_t>(shp) & 15u) == 0));

    if (H <= 2048 && (H & 7) == 0 && align16_n) {
        hc_combine_norm_fast2048_kernel<<<(unsigned int)(M * hc_count), 256, 0, stream>>>(
            resp, blkp, pinjp, shp, sgp, nwp, nhp, xnp,
            (int)(H >> 3), (int)hc_count, w_shared, static_cast<float>(eps));
    } else {
        hc_combine_norm_general_kernel<<<(unsigned int)(M * hc_count), 256, 0, stream>>>(
            resp, blkp, pinjp, shp, sgp, nwp, nhp, xnp,
            (int)H, (int)hc_count, w_shared, static_cast<float>(eps));
    }

    // Kernel 2 & 3: down+silu+inject -> up+sigmoid+gated_mean
    launch_hc_down_and_up(
        xnp, wdp, wip, reinterpret_cast<const bf16*>(w_up.data_ptr()),
        reinterpret_cast<bf16*>(lowrank.data_ptr()), inj_out_p,
        reinterpret_cast<bf16*>(block_input.data_ptr()),
        M, H, hc_count, R, D, stream);

    return {new_hidden, block_input, injection_out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_router_topk_bf16_two_stage", &fused_router_topk_bf16_two_stage_cuda,
          "Fused BF16 router GEMV + FP32 softmax + top-k + renormalize (two-stage all-SM)");
    m.def("fused_router_topk_bf16_single_cta", &fused_router_topk_bf16_single_cta_cuda,
          "Fused BF16 router GEMV + FP32 softmax + top-k + renormalize (single-CTA SMEM)");
    m.def("fused_shared_expert_bf16", &fused_shared_expert_bf16_cuda,
          "Fused BF16 shared_expert + shared_expert_gate + optional residual add (2 kernels)");
    m.def("fused_hc_post_mix", &fused_hc_post_mix_cuda,
          "Fused Qwen4Exp GatedResidual combine (post-mix) kernel");
    m.def("fused_hc_combine_and_mix", &fused_hc_combine_and_mix_cuda,
          "Fused Qwen4Exp GatedResidual combine+norm+down+silu+inject+up+gate_mix (3 kernels)");
}
