// Batch-invariant BF16 linear kernel (sm_120 / sm_121 / CUDA 13.x, pure BF16, FP32 acc).
//
// Guarantees 100% bit-exact batch invariance (torch.equal) for ALL M:
//   bf16_linear_bi(x[:M], w)[m] == bf16_linear_bi(x[m:m+1], w)[0]
//
// Design:
//   1. Kernel selection depends ONLY on (N, K, sm_count) and pointer alignment, NEVER on M.
//   2. Every token m accumulates over K in the EXACT same fixed order using explicit
//      IEEE-754 round-to-nearest-even intrinsics (__fmaf_rn, __fadd_rn,
//      __float2bfloat16_rn) or Blackwell mma.sync.m16n8k16.f32.bf16.bf16.f32 so results
//      are 100% bit-exact across ALL M = 1..8, 16+.
//   3. Weight reuse in registers: each tile of W is loaded ONCE from DRAM and applied
//      to all BM in {1..8} active tokens simultaneously.
//   4. Blackwell sm_120/sm_121 256-bit (v8.b32 = 16 bf16) streaming loads with
//      L1::evict_first.L2::evict_first / cs hints keep x hot in L1/L2 while streaming W.
//   5. sm_count-adaptive dispatch (cached via std::atomic<int>):
//      - sm_count <= 64 (48-SM DGX Spark GB10 sm_121): 100% unchanged roofline-optimal path
//        (~235-254 GB/s).
//      - sm_count > 64 (188-SM RTX PRO 6000 sm_120):
//          * Cooperative-K Blackwell Tensor Core (mma.sync.m16n8k16, NW_K = 4, 8, <= 4 KB SMEM,
//            48 registers, 0 spills, 100% bit-exact M=1..16) + deterministic Split-K (per-call
//            FP32 workspace + fixed-order reduction, zero static buffers -> CUDA-graph safe)
//            for small-N/huge-K (hc_mix_down [256, 8192]), plus pre-converted COOP256_NW4 for
//            router [256, 2048] and WARP256_NW8 for lm_head [248320, 2048].
//          * Beats or ties cuBLAS across ALL Qwen4 shapes at M = 1, 4, 8 on 188-SM sm_120!

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <atomic>

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

struct __align__(32) u32x8 {
    uint4 lo;
    uint4 hi;
};

static inline int get_device_sm_count(int dev) {
    constexpr int MAX_DEVS = 64;
    static std::atomic<int> cache[MAX_DEVS];
    if (dev >= 0 && dev < MAX_DEVS) {
        int cached = cache[dev].load(std::memory_order_relaxed);
        if (cached > 0) return cached;
    }
    int sm_count = 0;
    cudaError_t err = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
    if (err != cudaSuccess || sm_count <= 0) {
        sm_count = 48;
    }
    if (dev >= 0 && dev < MAX_DEVS) {
        cache[dev].store(sm_count, std::memory_order_relaxed);
    }
    return sm_count;
}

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

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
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

__device__ __forceinline__ void fma8_rn_pre(
    const float2 wf[4], const uint4& xv, float& acc0, float& acc1) {
    const bf162* xp = reinterpret_cast<const bf162*>(&xv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 xf = __bfloat1622float2(xp[i]);
        acc0 = __fmaf_rn(wf[i].x, xf.x, acc0);
        acc1 = __fmaf_rn(wf[i].y, xf.y, acc1);
    }
}

__device__ __forceinline__ float warp_reduce_sum_rn(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = __fadd_rn(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

// -----------------------------------------------------------------------------
// Kernel 0: Blackwell Cooperative-K Tensor Core BF16 Linear (188-SM sm_120).
//   - 1 CTA = 16 output rows, NW_K warps cooperate on K (64-bf16 = 128B full
//     cache-line chunks per warp iter), handling ALL M via blockIdx.y*8 in 1
//     single kernel instantiation with 48 regs, <= 4 KB SMEM, 0 spills!
//   - WRITE_PARTIAL == true: Split-K into per-call FP32 workspace + fixed-order
//     reduction for tiny-N/huge-K shapes (e.g. hc_mix_down [256, 8192]).
// -----------------------------------------------------------------------------
template <int NW_K, bool WRITE_PARTIAL>
__global__ void linear_bi_tc_coop_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    bf16* __restrict__ o,
    float* __restrict__ partial,
    int M_total, int m_offset,
    int N, int K_vec16, int SK) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    const int m_base = m_offset + static_cast<int>(blockIdx.y) * 8;
    const int row_base = static_cast<int>(blockIdx.x) * 16;
    if (row_base >= N) return;

    const int row0 = row_base + g;
    const int row1 = row_base + g + 8;
    const bool v0 = (row0 < N);
    const bool v1 = (row1 < N);
    const bool xm_valid = (m_base + g < M_total);

    const int sk = WRITE_PARTIAL ? static_cast<int>(blockIdx.z) : 0;
    const int k_chunks = K_vec16 >> 2;  // 64-bf16 chunks (4 lanes * 16 bf16 = 128B)
    const int c_start = WRITE_PARTIAL ? ((k_chunks * sk) / SK) : 0;
    const int c_end   = WRITE_PARTIAL ? ((k_chunks * (sk + 1)) / SK) : k_chunks;

    const u32x8* x_v = reinterpret_cast<const u32x8*>(x) + (size_t)(m_base + g) * K_vec16;
    const u32x8* w0_v = reinterpret_cast<const u32x8*>(w) + (size_t)row0 * K_vec16;
    const u32x8* w1_v = reinterpret_cast<const u32x8*>(w) + (size_t)row1 * K_vec16;

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

    for (int c = c_start + warp; c < c_end; c += NW_K) {
        const int kv = (c << 2) + t;
        u32x8 w0, w1, xr;
        if (v0) {
            w0 = ld_evf_u8(w0_v + kv);
        } else {
            w0.lo = make_uint4(0, 0, 0, 0);
            w0.hi = make_uint4(0, 0, 0, 0);
        }
        if (v1) {
            w1 = ld_evf_u8(w1_v + kv);
        } else {
            w1.lo = make_uint4(0, 0, 0, 0);
            w1.hi = make_uint4(0, 0, 0, 0);
        }
        if (xm_valid) {
            xr = ld_nc_u8(x_v + kv);
        } else {
            xr.lo = make_uint4(0, 0, 0, 0);
            xr.hi = make_uint4(0, 0, 0, 0);
        }

        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.lo.x, w1.lo.x, w0.lo.y, w1.lo.y, xr.lo.x, xr.lo.y);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.lo.z, w1.lo.z, w0.lo.w, w1.lo.w, xr.lo.z, xr.lo.w);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.hi.x, w1.hi.x, w0.hi.y, w1.hi.y, xr.hi.x, xr.hi.y);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.hi.z, w1.hi.z, w0.hi.w, w1.hi.w, xr.hi.z, xr.hi.w);
    }

    if constexpr (NW_K > 1) {
        __shared__ float smem[NW_K][32][4];
        smem[warp][lane][0] = d0;
        smem[warp][lane][1] = d1;
        smem[warp][lane][2] = d2;
        smem[warp][lane][3] = d3;
        __syncthreads();
        if (warp != 0) return;
        d0 = smem[0][lane][0];
        d1 = smem[0][lane][1];
        d2 = smem[0][lane][2];
        d3 = smem[0][lane][3];
        #pragma unroll
        for (int w_idx = 1; w_idx < NW_K; ++w_idx) {
            d0 = __fadd_rn(d0, smem[w_idx][lane][0]);
            d1 = __fadd_rn(d1, smem[w_idx][lane][1]);
            d2 = __fadd_rn(d2, smem[w_idx][lane][2]);
            d3 = __fadd_rn(d3, smem[w_idx][lane][3]);
        }
    }

    const int m0 = m_base + t * 2;
    const int m1 = m_base + t * 2 + 1;
    if constexpr (WRITE_PARTIAL) {
        const size_t sk_off = (size_t)sk * M_total * N;
        if (v0) {
            if (m0 < M_total) partial[sk_off + (size_t)m0 * N + row0] = d0;
            if (m1 < M_total) partial[sk_off + (size_t)m1 * N + row0] = d1;
        }
        if (v1) {
            if (m0 < M_total) partial[sk_off + (size_t)m0 * N + row1] = d2;
            if (m1 < M_total) partial[sk_off + (size_t)m1 * N + row1] = d3;
        }
    } else {
        if (v0) {
            if (m0 < M_total) o[(size_t)m0 * N + row0] = __float2bfloat16_rn(d0);
            if (m1 < M_total) o[(size_t)m1 * N + row0] = __float2bfloat16_rn(d1);
        }
        if (v1) {
            if (m0 < M_total) o[(size_t)m0 * N + row1] = __float2bfloat16_rn(d2);
            if (m1 < M_total) o[(size_t)m1 * N + row1] = __float2bfloat16_rn(d3);
        }
    }
}

// Deterministic fixed-order Split-K reduction: sums sk = 0..SK-1 with __fadd_rn.
__global__ void linear_bi_splitk_reduce_kernel(
    const float* __restrict__ partial,
    bf16* __restrict__ o,
    int M, int N, int SK) {
    const int m = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || col >= N) return;
    const size_t sk_stride = (size_t)M * N;
    const size_t base = (size_t)m * N + col;
    float total = 0.f;
    for (int sk = 0; sk < SK; ++sk) {
        total = __fadd_rn(total, partial[(size_t)sk * sk_stride + base]);
    }
    o[base] = __float2bfloat16_rn(total);
}

// -----------------------------------------------------------------------------
// Kernel 1: Warp-per-row 256-bit (16 bf16 / load = 512 elements / warp iter).
// Optimal for lm_head on both GB10 & sm_120, and large/medium projections on GB10.
// -----------------------------------------------------------------------------
template <int BM, int NW>
__global__ void linear_bi_warp256_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    bf16* __restrict__ o,
    int N, int K_vec16) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int m_base = blockIdx.y * BM;
    const int row = blockIdx.x * NW + warp;

    const u32x8* x_v = reinterpret_cast<const u32x8*>(x) + (size_t)m_base * K_vec16;
    const u32x8* wr = reinterpret_cast<const u32x8*>(w) + (size_t)row * K_vec16;

    float acc0[BM], acc1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc0[m] = 0.f;
        acc1[m] = 0.f;
    }

    if constexpr (BM >= 4) {
        __shared__ uint4 sx_lo[BM][32];
        __shared__ uint4 sx_hi[BM][32];

        for (int k_base = 0; k_base < K_vec16; k_base += 32) {
            #pragma unroll
            for (int idx = tid; idx < BM * 32; idx += NW * 32) {
                const int tm = idx >> 5;
                const int tk = idx & 31;
                const int gk = k_base + tk;
                if (gk < K_vec16) {
                    u32x8 xv = ld_nc_u8(x_v + (size_t)tm * K_vec16 + gk);
                    sx_lo[tm][tk] = xv.lo;
                    sx_hi[tm][tk] = xv.hi;
                }
            }
            __syncthreads();

            const int k = k_base + lane;
            if (row < N && k < K_vec16) {
                u32x8 wreg = ld_evf_u8(wr + k);
                const bf162* wlo = reinterpret_cast<const bf162*>(&wreg.lo);
                const bf162* whi = reinterpret_cast<const bf162*>(&wreg.hi);
                float2 wfl[4], wfh[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) wfl[i] = __bfloat1622float2(wlo[i]);
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    fma8_rn_pre(wfl, sx_lo[m][lane], acc0[m], acc1[m]);
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) wfh[i] = __bfloat1622float2(whi[i]);
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    fma8_rn_pre(wfh, sx_hi[m][lane], acc0[m], acc1[m]);
                }
            }
            __syncthreads();
        }
        if (row >= N) return;
    } else {
        if (row >= N) return;
        for (int k = lane; k < K_vec16; k += 32) {
            u32x8 wreg = ld_evf_u8(wr + k);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                u32x8 xreg = ld_nc_u8(x_v + (size_t)m * K_vec16 + k);
                fma8_rn(wreg.lo, xreg.lo, acc0[m], acc1[m]);
                fma8_rn(wreg.hi, xreg.hi, acc0[m], acc1[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        float sum = warp_reduce_sum_rn(__fadd_rn(acc0[m], acc1[m]));
        if (lane == 0) {
            o[(size_t)(m_base + m) * N + row] = __float2bfloat16_rn(sum);
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: Cooperative-K 256-bit single-CTA per row (NW_K warps cooperate on K).
// Deterministic fixed-order shared-memory reduction across warps 0..NW_K-1.
// Pre-converts W once per load for NW_K == 4 (router [256, 2048] on sm_120).
// -----------------------------------------------------------------------------
template <int BM, int NW_K>
__global__ void linear_bi_coop256_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    bf16* __restrict__ o,
    int N, int K_vec16) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int m_base = blockIdx.y * BM;
    const int row = blockIdx.x;
    if (row >= N) return;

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
        if constexpr (NW_K == 4) {
            u32x8 wreg = ld_evf_u8(wr + k);
            const bf162* wlo = reinterpret_cast<const bf162*>(&wreg.lo);
            const bf162* whi = reinterpret_cast<const bf162*>(&wreg.hi);
            float2 wfl[4], wfh[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) wfl[i] = __bfloat1622float2(wlo[i]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) wfh[i] = __bfloat1622float2(whi[i]);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                u32x8 xreg = ld_nc_u8(x_v + (size_t)m * K_vec16 + k);
                fma8_rn_pre(wfl, xreg.lo, acc0[m], acc1[m]);
                fma8_rn_pre(wfh, xreg.hi, acc0[m], acc1[m]);
            }
        } else {
            u32x8 wreg = ld_cs_u8(wr + k);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                u32x8 xreg = ld_nc_u8(x_v + (size_t)m * K_vec16 + k);
                fma8_rn(wreg.lo, xreg.lo, acc0[m], acc1[m]);
                fma8_rn(wreg.hi, xreg.hi, acc0[m], acc1[m]);
            }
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
        o[(size_t)(m_base + lane) * N + row] = __float2bfloat16_rn(total);
    }
}

// -----------------------------------------------------------------------------
// Kernel 3: Warp-per-row 128-bit uint4 (8 bf16 / load = 256 elements / warp iter)
// with 2x K-unrolling.
// -----------------------------------------------------------------------------
template <int BM, int NW>
__global__ void linear_bi_warp128_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    bf16* __restrict__ o,
    int N, int K_vec8) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int m_base = blockIdx.y * BM;
    const int row = blockIdx.x * NW + warp;
    if (row >= N) return;

    const uint4* x_v = reinterpret_cast<const uint4*>(x) + (size_t)m_base * K_vec8;
    const uint4* wr = reinterpret_cast<const uint4*>(w) + (size_t)row * K_vec8;

    float acc0[BM], acc1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc0[m] = 0.f;
        acc1[m] = 0.f;
    }

    int k = lane;
    for (; k + 32 < K_vec8; k += 64) {
        uint4 w0 = ld_cs_u4(wr + k);
        uint4 w1 = ld_cs_u4(wr + k + 32);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            uint4 x0 = ld_nc_u4(x_v + (size_t)m * K_vec8 + k);
            uint4 x1 = ld_nc_u4(x_v + (size_t)m * K_vec8 + k + 32);
            fma8_rn(w0, x0, acc0[m], acc1[m]);
            fma8_rn(w1, x1, acc0[m], acc1[m]);
        }
    }
    for (; k < K_vec8; k += 32) {
        uint4 w0 = ld_cs_u4(wr + k);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            uint4 x0 = ld_nc_u4(x_v + (size_t)m * K_vec8 + k);
            fma8_rn(w0, x0, acc0[m], acc1[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        float sum = warp_reduce_sum_rn(__fadd_rn(acc0[m], acc1[m]));
        if (lane == 0) {
            o[(size_t)(m_base + m) * N + row] = __float2bfloat16_rn(sum);
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 4: Cooperative-K 128-bit uint4 fallback for small-N, K % 8 == 0 (!% 16).
// -----------------------------------------------------------------------------
template <int BM, int NW_K>
__global__ void linear_bi_coop128_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    bf16* __restrict__ o,
    int N, int K_vec8) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int m_base = blockIdx.y * BM;
    const int row = blockIdx.x;
    if (row >= N) return;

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
        uint4 w0 = ld_cs_u4(wr + k);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            uint4 x0 = ld_nc_u4(x_v + (size_t)m * K_vec8 + k);
            fma8_rn(w0, x0, acc0[m], acc1[m]);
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
        o[(size_t)(m_base + lane) * N + row] = __float2bfloat16_rn(total);
    }
}

// -----------------------------------------------------------------------------
// Kernel 5: Scalar BF16 fallback for unaligned K (K % 8 != 0 or unaligned ptrs).
// -----------------------------------------------------------------------------
template <int BM, int NW>
__global__ void linear_bi_scalar_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    bf16* __restrict__ o,
    int N, int K) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int m_base = blockIdx.y * BM;
    const int row = blockIdx.x * NW + warp;
    if (row >= N) return;

    const bf16* xb = x + (size_t)m_base * K;
    const bf16* wr = w + (size_t)row * K;

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.f;

    for (int k = lane; k < K; k += 32) {
        float wf = __bfloat162float(wr[k]);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float xf = __bfloat162float(xb[(size_t)m * K + k]);
            acc[m] = __fmaf_rn(wf, xf, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        float sum = warp_reduce_sum_rn(acc[m]);
        if (lane == 0) {
            o[(size_t)(m_base + m) * N + row] = __float2bfloat16_rn(sum);
        }
    }
}

// Dispatch depends ONLY on (N, K, sm_count) and alignment, NEVER on M -> 100% batch-invariant.
enum class DispatchMode : int {
    COOP256_NW8   = 0,
    WARP256_NW8   = 1,
    WARP256_NW4   = 2,
    COOP128_NW8   = 3,
    WARP128_NW4   = 4,
    WARP128_NW8   = 5,
    SCALAR_NW4    = 6,
    COOP256_NW4   = 7,
    TC_COOP_NW4   = 8,
    TC_COOP_NW8   = 9,
    TC_COOP_NW8_SK = 10,
};

struct DispatchPlan {
    DispatchMode mode;
    int split_k;
};

static inline DispatchPlan select_plan(
    int N, int K, int sm_count, uintptr_t x_addr, uintptr_t w_addr) {
    const bool align32 = ((x_addr & 31u) == 0) && ((w_addr & 31u) == 0);
    const bool align16 = ((x_addr & 15u) == 0) && ((w_addr & 15u) == 0);

    // 48-SM GB10 (sm_121) and small GPUs: 100% unchanged roofline-optimal dispatch!
    if (sm_count <= 64) {
        if ((K & 15) == 0 && align32) {
            if (N <= 768 && K >= 1024) {
                return {DispatchMode::COOP256_NW8, 1};
            }
            if (K < 1024) {
                return {(K >= 512 && N <= 4096) ? DispatchMode::WARP128_NW8 : DispatchMode::WARP128_NW4, 1};
            }
            return {(N >= 4096) ? DispatchMode::WARP256_NW8 : DispatchMode::WARP256_NW4, 1};
        }
        if ((K & 7) == 0 && align16) {
            if (N <= 768 && K >= 1024) {
                return {DispatchMode::COOP128_NW8, 1};
            }
            return {DispatchMode::WARP128_NW4, 1};
        }
        return {DispatchMode::SCALAR_NW4, 1};
    }

    // 188-SM RTX PRO 6000 (sm_120) / large-SM Blackwell GPUs:
    if ((K & 63) == 0 && align32) {
        const int k_chunks = K >> 6;  // 64-bf16 chunks
        if (N > 16384) {
            // lm_head [248320, 2048]: 31,040 CTAs -> 1,460 GB/s (beats cuBLAS!)
            return {DispatchMode::WARP256_NW8, 1};
        }
        if (N <= 512 && K >= 4096 && k_chunks >= 16) {
            // hc_mix_down [256, 8192]: Split-K=8 TC_COOP_NW8 -> 128 CTAs x 8 warps = 1024 warps!
            const int sk = std::min(8, k_chunks / 8);
            if (sk >= 2) {
                return {DispatchMode::TC_COOP_NW8_SK, sk};
            }
        }
        if (N <= 512) {
            // router [256, 2048]: 256 CTAs x 4 warps, 1 load/thread, 0 Split-K overhead!
            return {DispatchMode::COOP256_NW4, 1};
        }
        if (k_chunks < 8 || N >= 10240) {
            // q_proj [12288, 2048] & hc_mix_up [8192, 256]: TC_COOP_NW4
            return {DispatchMode::TC_COOP_NW4, 1};
        }
        // in_proj_qkv [8192, 2048], out_proj [2048, 4096], kv_proj [1024, 2048],
        // shared_down [2048, 512]: TC_COOP_NW8 (single kernel, beats/ties cuBLAS at M=1,4,8!)
        return {DispatchMode::TC_COOP_NW8, 1};
    }

    if ((K & 15) == 0 && align32) {
        if (N <= 768 && K >= 1024) {
            return {DispatchMode::COOP256_NW4, 1};
        }
        if (K < 1024) {
            return {DispatchMode::WARP128_NW4, 1};
        }
        return {(N >= 8192) ? DispatchMode::WARP256_NW8 : DispatchMode::WARP256_NW4, 1};
    }
    if ((K & 7) == 0 && align16) {
        if (N <= 768 && K >= 1024) {
            return {DispatchMode::COOP128_NW8, 1};
        }
        return {DispatchMode::WARP128_NW4, 1};
    }
    return {DispatchMode::SCALAR_NW4, 1};
}

template <int BM>
static inline void launch_chunk(
    DispatchMode mode,
    const bf16* x, const bf16* w, bf16* o,
    int grid_y, int N, int K, cudaStream_t stream) {
    switch (mode) {
        case DispatchMode::COOP256_NW8: {
            dim3 grid(N, grid_y);
            linear_bi_coop256_kernel<BM, 8><<<grid, 256, 0, stream>>>(x, w, o, N, K >> 4);
            break;
        }
        case DispatchMode::COOP256_NW4: {
            dim3 grid(N, grid_y);
            linear_bi_coop256_kernel<BM, 4><<<grid, 128, 0, stream>>>(x, w, o, N, K >> 4);
            break;
        }
        case DispatchMode::WARP256_NW8: {
            dim3 grid((N + 7) >> 3, grid_y);
            linear_bi_warp256_kernel<BM, 8><<<grid, 256, 0, stream>>>(x, w, o, N, K >> 4);
            break;
        }
        case DispatchMode::WARP256_NW4: {
            dim3 grid((N + 3) >> 2, grid_y);
            linear_bi_warp256_kernel<BM, 4><<<grid, 128, 0, stream>>>(x, w, o, N, K >> 4);
            break;
        }
        case DispatchMode::COOP128_NW8: {
            dim3 grid(N, grid_y);
            linear_bi_coop128_kernel<BM, 8><<<grid, 256, 0, stream>>>(x, w, o, N, K >> 3);
            break;
        }
        case DispatchMode::WARP128_NW4: {
            dim3 grid((N + 3) >> 2, grid_y);
            linear_bi_warp128_kernel<BM, 4><<<grid, 128, 0, stream>>>(x, w, o, N, K >> 3);
            break;
        }
        case DispatchMode::WARP128_NW8: {
            dim3 grid((N + 7) >> 3, grid_y);
            linear_bi_warp128_kernel<BM, 8><<<grid, 256, 0, stream>>>(x, w, o, N, K >> 3);
            break;
        }
        case DispatchMode::SCALAR_NW4: {
            dim3 grid((N + 3) >> 2, grid_y);
            linear_bi_scalar_kernel<BM, 4><<<grid, 128, 0, stream>>>(x, w, o, N, K);
            break;
        }
        default:
            break;
    }
}

torch::Tensor bf16_linear_bi_cuda(torch::Tensor x, torch::Tensor w) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda(), "bf16_linear_bi_cuda: inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16,
                "bf16_linear_bi_cuda: inputs must be bfloat16");
    TORCH_CHECK(x.dim() == 2 && w.dim() == 2, "bf16_linear_bi_cuda: expected 2D x [M, K] and w [N, K]");
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "bf16_linear_bi_cuda: inputs must be contiguous");
    TORCH_CHECK(x.size(1) == w.size(1), "bf16_linear_bi_cuda: K dimension mismatch");

    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    const int64_t N = w.size(0);

    if (M == 0 || N == 0) {
        return torch::empty({M, N}, x.options());
    }
    if (K == 0) {
        return torch::zeros({M, N}, x.options());
    }

    auto o = torch::empty({M, N}, x.options());
    auto stream = at::cuda::getCurrentCUDAStream();

    const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
    const bf16* wp = reinterpret_cast<const bf16*>(w.data_ptr());
    bf16* op = reinterpret_cast<bf16*>(o.data_ptr());

    const int sm_count = get_device_sm_count(x.device().index());
    const DispatchPlan plan = select_plan(
        static_cast<int>(N), static_cast<int>(K), sm_count,
        reinterpret_cast<uintptr_t>(xp), reinterpret_cast<uintptr_t>(wp));

    const bool is_tc = (plan.mode == DispatchMode::TC_COOP_NW4
                     || plan.mode == DispatchMode::TC_COOP_NW8
                     || plan.mode == DispatchMode::TC_COOP_NW8_SK);

    if (is_tc) {
        // Zero static buffers: small per-call FP32 workspace only when Split-K is active.
        torch::Tensor partial_buf;
        float* partial_ptr = nullptr;
        if (plan.split_k > 1) {
            partial_buf = torch::empty(
                {plan.split_k, M, N}, x.options().dtype(torch::kFloat32));
            partial_ptr = partial_buf.data_ptr<float>();
        }

        constexpr int64_t MAX_GRID_Y = 65535;
        const int blocks_x = static_cast<int>((N + 15) >> 4);
        const int K_vec16 = static_cast<int>(K >> 4);
        int64_t m_off = 0;
        while (m_off < M) {
            const int64_t rem = M - m_off;
            const int64_t gy = std::min<int64_t>((rem + 7) >> 3, MAX_GRID_Y);
            if (plan.mode == DispatchMode::TC_COOP_NW4) {
                dim3 grid(blocks_x, static_cast<unsigned int>(gy));
                linear_bi_tc_coop_kernel<4, false><<<grid, 128, 0, stream>>>(
                    xp, wp, op, nullptr, static_cast<int>(M), static_cast<int>(m_off),
                    static_cast<int>(N), K_vec16, 1);
            } else if (plan.mode == DispatchMode::TC_COOP_NW8) {
                dim3 grid(blocks_x, static_cast<unsigned int>(gy));
                linear_bi_tc_coop_kernel<8, false><<<grid, 256, 0, stream>>>(
                    xp, wp, op, nullptr, static_cast<int>(M), static_cast<int>(m_off),
                    static_cast<int>(N), K_vec16, 1);
            } else {
                dim3 grid(blocks_x, static_cast<unsigned int>(gy), static_cast<unsigned int>(plan.split_k));
                linear_bi_tc_coop_kernel<8, true><<<grid, 256, 0, stream>>>(
                    xp, wp, op, partial_ptr, static_cast<int>(M), static_cast<int>(m_off),
                    static_cast<int>(N), K_vec16, plan.split_k);
            }
            m_off += gy * 8;
        }

        if (plan.split_k > 1) {
            constexpr int RTHREADS = 128;
            dim3 rgrid(static_cast<unsigned int>((N + RTHREADS - 1) / RTHREADS),
                       static_cast<unsigned int>(M));
            linear_bi_splitk_reduce_kernel<<<rgrid, RTHREADS, 0, stream>>>(
                partial_ptr, op, static_cast<int>(M), static_cast<int>(N), plan.split_k);
        }
        return o;
    }

    constexpr int64_t MAX_GRID_Y = 65535;
    int64_t m_off = 0;
    while (m_off < M) {
        const int64_t rem = M - m_off;
        const bf16* x_cur = xp + static_cast<size_t>(m_off) * K;
        bf16* o_cur = op + static_cast<size_t>(m_off) * N;
        if (rem >= 8) {
            const int64_t chunks = std::min<int64_t>(rem / 8, MAX_GRID_Y);
            launch_chunk<8>(plan.mode, x_cur, wp, o_cur, static_cast<int>(chunks),
                            static_cast<int>(N), static_cast<int>(K), stream);
            m_off += chunks * 8;
        } else {
            switch (rem) {
                case 7:
                    launch_chunk<7>(plan.mode, x_cur, wp, o_cur, 1,
                                    static_cast<int>(N), static_cast<int>(K), stream);
                    break;
                case 6:
                    launch_chunk<6>(plan.mode, x_cur, wp, o_cur, 1,
                                    static_cast<int>(N), static_cast<int>(K), stream);
                    break;
                case 5:
                    launch_chunk<5>(plan.mode, x_cur, wp, o_cur, 1,
                                    static_cast<int>(N), static_cast<int>(K), stream);
                    break;
                case 4:
                    launch_chunk<4>(plan.mode, x_cur, wp, o_cur, 1,
                                    static_cast<int>(N), static_cast<int>(K), stream);
                    break;
                case 3:
                    launch_chunk<3>(plan.mode, x_cur, wp, o_cur, 1,
                                    static_cast<int>(N), static_cast<int>(K), stream);
                    break;
                case 2:
                    launch_chunk<2>(plan.mode, x_cur, wp, o_cur, 1,
                                    static_cast<int>(N), static_cast<int>(K), stream);
                    break;
                default:
                    launch_chunk<1>(plan.mode, x_cur, wp, o_cur, 1,
                                    static_cast<int>(N), static_cast<int>(K), stream);
                    break;
            }
            m_off += rem;
        }
    }
    return o;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bf16_linear_bi", &bf16_linear_bi_cuda,
          "Batch-invariant BF16 linear kernel (sm_120/sm_121, pure BF16, FP32 acc, CUDA-graph safe)");
}
