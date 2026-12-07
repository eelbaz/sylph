// Lossless draft-only linear & lm_head CUDA C++ kernels for Blackwell sm_120 / sm_121 (CUDA 13.x).
//
// Provides two memory-bandwidth-bound quantized draft paths:
//   1. Symmetric Group-128 INT4 (pack_int4_lm_head + int4_lm_head_forward /
//      int4_linear_forward + int4_shortlist_lm_head_forward):
//      - w_q [V, K/8] int32 (or [V, K/2] uint8 view; 8 unsigned nibbles q+8 in [0..15] per uint32)
//      - scales [V, K/128] bfloat16 (MSE-optimal clipped max(|w_group|) / 7.0, min 1e-7)
//      - Native 1-pass M in {1..8} weight reuse: reads w_q ONCE from DRAM for ALL M = 1..8!
//      - Blackwell Tensor Core path (K % 256 == 0, 32B-aligned):
//          * 256-bit v8.b32 L1/L2::evict_first streaming weight loads (128B full cache lines!)
//          * Zero-I2F 2-inst LOP3+HSUB2 -> bf162 nibble unpacking + native __hmul2 BF16 scaling
//          * mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (16 rows x 8 tokens / warp)
//          * Cooperative-K (NW_K = 2, 4, 8) with deterministic SMEM reduction (<= 4 KB SMEM)
//          * sm_count-adaptive deterministic Split-K (per-call FP32 workspace + fixed-order
//            reduction, zero static buffers -> 100% multi-pool CUDA-graph safe) on 188-SM sm_120
//          * Fused 128-bit vectorized shortlist tail fill (-1e4) in the same kernel launch!
//      - General fallback path (any K % 128 == 0 or 16B-only aligned w_q):
//          * 1024-elem BF16 SMEM X staging (<= 20 KB at BM=8) + 128-bit uint4 streaming loads +
//            LOP3+HSUB2 decode -> 0 register spills across BM = 1..8!
//   2. Per-Row FP8 float8_e4m3fn Dense Linear & lm_head (pack_fp8_lm_head +
//      fp8_row_linear_forward / fp8_lm_head_forward):
//      - w_fp8 [N, K] float8_e4m3fn (or uint8 view), row_scales [N] float32
//      - Native 1-pass M in {1..8} Blackwell Tensor Core path (K % 128 == 0, 32B-aligned):
//          * 256-bit v8.b32 L1/L2::evict_first streaming weight loads (128B full cache lines!)
//          * Hardware cvt.rn.f16x2.e4m3x2 -> f32 -> bf162 (100% exact, 0 FP16 activation overflow)
//          * mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (16 rows x 8 tokens / warp)
//          * sm_count-adaptive Cooperative-K (NW_K = 2, 4, 8) + deterministic Split-K
//            (per-call FP32 workspace + fixed-order __fadd_rn reduction, row_scales applied ONCE
//            at epilogue, zero static buffers -> 100% multi-pool CUDA-graph safe)
//      - General K % 64 == 0 TC128 path (128-bit uint4 streaming loads, 1-pass M = 1..8)
//        and scalar arbitrary-K fallback path.
//
// Guarantees:
//   - Zero register spills (0 bytes stack frame / spill stores / spill loads) on sm_120 & sm_121.
//   - Zero static torch::Tensor scratch buffers (100% multi-pool CUDA-graph safe).
//   - 100% bit-exact batch invariance (torch.equal(out_M[m], out_1[0])) for ALL M
//     using fixed-order IEEE-754 RN intrinsics and M-independent kernel/Split-K dispatch.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <string.h>
#include <algorithm>
#include <atomic>
#include <tuple>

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
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    u32x8 v;
    v.lo = ld_cs_u4(p);
    v.hi = ld_cs_u4(p + 1);
    return v;
#endif
}

__device__ __forceinline__ bf16 ld_cs_bf16(const bf16* ptr) {
    uint16_t bits;
    asm volatile("ld.global.cs.u16 %0, [%1];"
                 : "=h"(bits)
                 : "l"(ptr));
    bf16 v;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

__device__ __forceinline__ float warp_reduce_sum_rn(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = __fadd_rn(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum_all(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    return val;
}

// =============================================================================
// 1. Symmetric Group-128 INT4 Packing & Forward Kernels
// =============================================================================

__device__ __forceinline__ int quant_int4_signed(float v, float inv_s) {
    int q = __float2int_rn(v * inv_s);
    return q < -8 ? -8 : (q > 7 ? 7 : q);
}

__device__ __forceinline__ uint32_t quant_int4_nibble(float v, float inv_s) {
    return static_cast<uint32_t>(quant_int4_signed(v, inv_s) + 8);
}

__device__ __forceinline__ float sq_err4(
    float a, float b, float c, float d, float s_eff, float inv_s) {
    float ea = a - static_cast<float>(quant_int4_signed(a, inv_s)) * s_eff;
    float eb = b - static_cast<float>(quant_int4_signed(b, inv_s)) * s_eff;
    float ec = c - static_cast<float>(quant_int4_signed(c, inv_s)) * s_eff;
    float ed = d - static_cast<float>(quant_int4_signed(d, inv_s)) * s_eff;
    return ea * ea + eb * eb + ec * ec + ed * ed;
}

template <int NW>
__global__ void pack_int4_lm_head_kernel(
    const bf16* __restrict__ w,
    int32_t* __restrict__ w_q,
    bf16* __restrict__ scales,
    int V, int K, int num_groups) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row = blockIdx.x * NW + warp;
    const int g = blockIdx.y;
    if (row >= V || g >= num_groups) return;

    // 1 warp handles 1 group of 128 elements -> 4 bf16 per lane (8 bytes).
    const bf16* wg = w + (size_t)row * K + (size_t)g * 128 + (lane << 2);
    const bf162* wg2 = reinterpret_cast<const bf162*>(wg);
    float2 f01 = __bfloat1622float2(wg2[0]);
    float2 f23 = __bfloat1622float2(wg2[1]);

    float local_max = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)),
                            fmaxf(fabsf(f23.x), fabsf(f23.y)));
    float group_max = warp_reduce_max(local_max);
    float base_scale = fmaxf(group_max / 7.0f, 1e-7f);

    // Per-group MSE-optimal scale selection over symmetric clip factors.
    // Preserves exact scale=max/7.0 for uniform/bounded weights while cutting
    // Gaussian & heavy-tailed LLM quantization MSE by ~30%.
    constexpr float ALPHAS[5] = {1.00f, 0.92f, 0.85f, 0.78f, 0.72f};
    bf16 best_scale_bf16 = __float2bfloat16_rn(base_scale);
    float best_s_eff = fmaxf(__bfloat162float(best_scale_bf16), 1e-7f);
    float best_mse = 1e38f;

    if (group_max > 0.f) {
        #pragma unroll
        for (int a = 0; a < 5; ++a) {
            bf16 cand_bf16 = __float2bfloat16_rn(fmaxf(base_scale * ALPHAS[a], 1e-7f));
            float s_eff = fmaxf(__bfloat162float(cand_bf16), 1e-7f);
            float inv_s = 1.0f / s_eff;
            float err = sq_err4(f01.x, f01.y, f23.x, f23.y, s_eff, inv_s);
            float total_err = warp_reduce_sum_all(err);
            if (total_err < best_mse) {
                best_mse = total_err;
                best_scale_bf16 = cand_bf16;
                best_s_eff = s_eff;
            }
        }
    }

    float inv_s = 1.0f / best_s_eff;
    if (lane == 0) {
        scales[(size_t)row * num_groups + g] = best_scale_bf16;
    }

    uint32_t lo16 = quant_int4_nibble(f01.x, inv_s)
                  | (quant_int4_nibble(f01.y, inv_s) << 4)
                  | (quant_int4_nibble(f23.x, inv_s) << 8)
                  | (quant_int4_nibble(f23.y, inv_s) << 12);

    uint32_t hi16 = __shfl_down_sync(0xffffffff, lo16, 1);
    if ((lane & 1) == 0) {
        uint32_t packed = lo16 | (hi16 << 16);
        w_q[(size_t)row * (K >> 3) + (g << 4) + (lane >> 1)] = static_cast<int32_t>(packed);
    }
}

// Fast zero-I2F FP16x2 nibble unpacking via LOP3 + HSUB2 (for u4 fallback path):
__device__ __forceinline__ float2 unpack_int4_pair_to_float2(uint32_t shifted_word) {
    uint32_t hbits;
    asm("lop3.b32 %0, %1, 0x000F000F, 0x64006400, 0xEA;"
        : "=r"(hbits)
        : "r"(shifted_word));
    uint32_t bias_bits = 0x64086408u;  // half2(1032.0, 1032.0)
    __half2 h, b;
    memcpy(&h, &hbits, sizeof(h));
    memcpy(&b, &bias_bits, sizeof(b));
    return __half22float2(__hsub2(h, b));
}

// Fast zero-I2F BF16x2 nibble unpacking + scale via LOP3 + HSUB2 + HMUL2 (for TC path):
// For unsigned nibbles n_lo, n_hi in [0..15] at bits [3:0] and [19:16]:
//   lop3((word & 0x000F000F) | 0x43004300) == bf162(128.0 + n_lo, 128.0 + n_hi) [exact!]
//   __hsub2(..., bf162(136.0, 136.0))      == bf162(n_lo - 8, n_hi - 8)         [exact!]
__device__ __forceinline__ uint32_t unpack_int4_scaled_bf162(uint32_t shifted_word, bf162 sc2) {
    uint32_t bbits;
    asm("lop3.b32 %0, %1, 0x000F000F, 0x43004300, 0xEA;"
        : "=r"(bbits)
        : "r"(shifted_word));
    uint32_t bias = 0x43084308u;  // bf162(136.0, 136.0)
    bf162 h, b, res;
    memcpy(&h, &bbits, 4);
    memcpy(&b, &bias, 4);
    res = __hmul2(__hsub2(h, b), sc2);
    uint32_t out;
    memcpy(&out, &res, 4);
    return out;
}

__device__ __forceinline__ void permute_bf16x8_for_int4(
    const uint4& xv, uint32_t& p04, uint32_t& p15, uint32_t& p26, uint32_t& p37) {
    // xv = (x0,x1), (x2,x3), (x4,x5), (x6,x7) -> (x0,x4), (x1,x5), (x2,x6), (x3,x7)
    p04 = __byte_perm(xv.x, xv.z, 0x5410);
    p15 = __byte_perm(xv.x, xv.z, 0x7632);
    p26 = __byte_perm(xv.y, xv.w, 0x5410);
    p37 = __byte_perm(xv.y, xv.w, 0x7632);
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

static constexpr int INT4_TILE_LANES   = 32;
static constexpr int INT4_U4_STRIDE_32 = 5;  // 4 uint4 + 1 pad -> 0 bank conflicts (20 KB at BM=8)
static constexpr int INT4_FILL_ITERS   = 4;  // 4 * (NW*32) * 8 bf16 elems / fill CTA

template <int NW>
__device__ __forceinline__ void fill_shortlist_tail_cta_m(
    bf16* __restrict__ o,
    int m_base,
    int M_total,
    int V_short,
    int full_V,
    int fill_bid,
    float fill_value) {
    constexpr int THREADS = NW * 32;
    constexpr int ELEMS_PER_CTA = THREADS * 8 * INT4_FILL_ITERS;
    const int tid = threadIdx.x;
    const int base_off = V_short + fill_bid * ELEMS_PER_CTA;
    const bf16 fv = __float2bfloat16_rn(fill_value);
    uint16_t fbits;
    memcpy(&fbits, &fv, sizeof(fbits));
    const uint32_t fpair = static_cast<uint32_t>(fbits) | (static_cast<uint32_t>(fbits) << 16);
    const uint4 fu4 = make_uint4(fpair, fpair, fpair, fpair);

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int gm = m_base + m;
        if (gm >= M_total) break;
        bf16* row_o = o + (size_t)gm * full_V;
        #pragma unroll
        for (int it = 0; it < INT4_FILL_ITERS; ++it) {
            const int col = base_off + (it * THREADS + tid) * 8;
            if (col >= full_V) break;
            if (col + 8 <= full_V && ((reinterpret_cast<uintptr_t>(row_o + col) & 15u) == 0u)) {
                *reinterpret_cast<uint4*>(row_o + col) = fu4;
            } else {
                for (int j = 0; j < 8; ++j) {
                    if (col + j < full_V) row_o[col + j] = fv;
                }
            }
        }
    }
}

template <int BM, int NW>
__device__ __forceinline__ void fill_shortlist_tail_cta(
    bf16* __restrict__ o,
    int m_base,
    int V_short,
    int full_V,
    int fill_bid,
    float fill_value) {
    constexpr int THREADS = NW * 32;
    constexpr int ELEMS_PER_CTA = THREADS * 8 * INT4_FILL_ITERS;
    const int tid = threadIdx.x;
    const int base_off = V_short + fill_bid * ELEMS_PER_CTA;
    const bf16 fv = __float2bfloat16_rn(fill_value);
    uint16_t fbits;
    memcpy(&fbits, &fv, sizeof(fbits));
    const uint32_t fpair = static_cast<uint32_t>(fbits) | (static_cast<uint32_t>(fbits) << 16);
    const uint4 fu4 = make_uint4(fpair, fpair, fpair, fpair);

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        bf16* row_o = o + (size_t)(m_base + m) * full_V;
        #pragma unroll
        for (int it = 0; it < INT4_FILL_ITERS; ++it) {
            const int col = base_off + (it * THREADS + tid) * 8;
            if (col >= full_V) break;
            if (col + 8 <= full_V && ((reinterpret_cast<uintptr_t>(row_o + col) & 15u) == 0u)) {
                *reinterpret_cast<uint4*>(row_o + col) = fu4;
            } else {
                for (int j = 0; j < 8; ++j) {
                    if (col + j < full_V) row_o[col + j] = fv;
                }
            }
        }
    }
}

// =============================================================================
// 1a. Blackwell 256-bit Cooperative-K Tensor Core INT4 Kernel (K % 256 == 0)
//   - 1 CTA = 16 output rows, NW_K warps cooperate on K (256-weight = 128B full
//     cache-line chunks per warp iter), handling M = 1..8 in ONE pass (and M > 8
//     via blockIdx.y) with 0 register spills and <= 4 KB SMEM!
//   - Fuses vectorized shortlist tail fill (-1e4) when WRITE_PARTIAL == false.
//   - Supports deterministic Split-K (WRITE_PARTIAL == true) on 188-SM sm_120.
// =============================================================================
template <int NW_K, bool WRITE_PARTIAL>
__global__ void int4_tc256_coop_kernel(
    const bf16* __restrict__ x,
    const int32_t* __restrict__ w_q,
    const bf16* __restrict__ scales,
    bf16* __restrict__ o,
    float* __restrict__ partial,
    int M_total, int m_offset,
    int V, int out_stride, int compute_blocks, float fill_value,
    int K, int SK) {
    const int m_base = m_offset + static_cast<int>(blockIdx.y) * 8;
    if constexpr (!WRITE_PARTIAL) {
        if (static_cast<int>(blockIdx.x) >= compute_blocks) {
            fill_shortlist_tail_cta_m<NW_K>(
                o, m_base, M_total, V, out_stride,
                static_cast<int>(blockIdx.x) - compute_blocks, fill_value);
            return;
        }
    }

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    const int row_base = static_cast<int>(blockIdx.x) * 16;
    if (row_base >= V) return;
    const int row0 = row_base + g;
    const int row1 = row_base + g + 8;
    const bool v0 = (row0 < V);
    const bool v1 = (row1 < V);
    const bool xm_valid = (m_base + g < M_total);

    const int K_vec64 = K >> 6;     // u32x8 = 64 INT4 weights (32 bytes)
    const int K_x_u8 = K >> 4;      // u32x8 = 16 bf16 activations (32 bytes)
    const int num_groups = K >> 7;  // 128-weight scale groups
    const int num_pairs = K >> 8;   // 256-weight chunks (4 lanes * 64 weights = 128B!)

    const int sk = WRITE_PARTIAL ? static_cast<int>(blockIdx.z) : 0;
    const int p_start = WRITE_PARTIAL ? ((num_pairs * sk) / SK) : 0;
    const int p_end   = WRITE_PARTIAL ? ((num_pairs * (sk + 1)) / SK) : num_pairs;

    const u32x8* x_u8 = reinterpret_cast<const u32x8*>(x) + (size_t)(m_base + g) * K_x_u8;
    const u32x8* w0_u8 = reinterpret_cast<const u32x8*>(w_q) + (size_t)row0 * K_vec64;
    const u32x8* w1_u8 = reinterpret_cast<const u32x8*>(w_q) + (size_t)row1 * K_vec64;

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

    for (int p = p_start + warp; p < p_end; p += NW_K) {
        const int kv = (p << 2) + t;
        const int grp = (p << 1) + (t >> 1);  // t=0,1 -> group 2p; t=2,3 -> group 2p+1
        u32x8 w0, w1;
        if (v0) {
            w0 = ld_evf_u8(w0_u8 + kv);
        } else {
            w0.lo = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
            w0.hi = w0.lo;
        }
        if (v1) {
            w1 = ld_evf_u8(w1_u8 + kv);
        } else {
            w1.lo = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
            w1.hi = w1.lo;
        }

        const bf16 s0 = v0 ? ld_cs_bf16(scales + (size_t)row0 * num_groups + grp)
                           : __float2bfloat16_rn(0.f);
        const bf16 s1 = v1 ? ld_cs_bf16(scales + (size_t)row1 * num_groups + grp)
                           : __float2bfloat16_rn(0.f);
        const bf162 sc0 = __bfloat162bfloat162(s0);
        const bf162 sc1 = __bfloat162bfloat162(s1);

        const uint32_t w0a[8] = {
            w0.lo.x, w0.lo.y, w0.lo.z, w0.lo.w, w0.hi.x, w0.hi.y, w0.hi.z, w0.hi.w};
        const uint32_t w1a[8] = {
            w1.lo.x, w1.lo.y, w1.lo.z, w1.lo.w, w1.hi.x, w1.hi.y, w1.hi.z, w1.hi.w};
        const int x_u8_base = kv << 2;

        #pragma unroll
        for (int xu = 0; xu < 4; ++xu) {
            u32x8 xr;
            if (xm_valid) {
                xr = ld_nc_u8(x_u8 + x_u8_base + xu);
            } else {
                xr.lo = make_uint4(0, 0, 0, 0);
                xr.hi = make_uint4(0, 0, 0, 0);
            }

            uint32_t b04, b15, b26, b37;
            permute_bf16x8_for_int4(xr.lo, b04, b15, b26, b37);
            {
                const uint32_t ww0 = w0a[xu * 2];
                const uint32_t ww1 = w1a[xu * 2];
                mma_m16n8k16_bf16(
                    d0, d1, d2, d3,
                    unpack_int4_scaled_bf162(ww0, sc0),
                    unpack_int4_scaled_bf162(ww1, sc1),
                    unpack_int4_scaled_bf162(ww0 >> 4, sc0),
                    unpack_int4_scaled_bf162(ww1 >> 4, sc1),
                    b04, b15);
                mma_m16n8k16_bf16(
                    d0, d1, d2, d3,
                    unpack_int4_scaled_bf162(ww0 >> 8, sc0),
                    unpack_int4_scaled_bf162(ww1 >> 8, sc1),
                    unpack_int4_scaled_bf162(ww0 >> 12, sc0),
                    unpack_int4_scaled_bf162(ww1 >> 12, sc1),
                    b26, b37);
            }
            permute_bf16x8_for_int4(xr.hi, b04, b15, b26, b37);
            {
                const uint32_t ww0 = w0a[xu * 2 + 1];
                const uint32_t ww1 = w1a[xu * 2 + 1];
                mma_m16n8k16_bf16(
                    d0, d1, d2, d3,
                    unpack_int4_scaled_bf162(ww0, sc0),
                    unpack_int4_scaled_bf162(ww1, sc1),
                    unpack_int4_scaled_bf162(ww0 >> 4, sc0),
                    unpack_int4_scaled_bf162(ww1 >> 4, sc1),
                    b04, b15);
                mma_m16n8k16_bf16(
                    d0, d1, d2, d3,
                    unpack_int4_scaled_bf162(ww0 >> 8, sc0),
                    unpack_int4_scaled_bf162(ww1 >> 8, sc1),
                    unpack_int4_scaled_bf162(ww0 >> 12, sc0),
                    unpack_int4_scaled_bf162(ww1 >> 12, sc1),
                    b26, b37);
            }
        }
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
        const size_t sk_off = (size_t)sk * M_total * V;
        if (v0) {
            if (m0 < M_total) partial[sk_off + (size_t)m0 * V + row0] = d0;
            if (m1 < M_total) partial[sk_off + (size_t)m1 * V + row0] = d1;
        }
        if (v1) {
            if (m0 < M_total) partial[sk_off + (size_t)m0 * V + row1] = d2;
            if (m1 < M_total) partial[sk_off + (size_t)m1 * V + row1] = d3;
        }
    } else {
        if (v0) {
            if (m0 < M_total) o[(size_t)m0 * out_stride + row0] = __float2bfloat16_rn(d0);
            if (m1 < M_total) o[(size_t)m1 * out_stride + row0] = __float2bfloat16_rn(d1);
        }
        if (v1) {
            if (m0 < M_total) o[(size_t)m0 * out_stride + row1] = __float2bfloat16_rn(d2);
            if (m1 < M_total) o[(size_t)m1 * out_stride + row1] = __float2bfloat16_rn(d3);
        }
    }
}

// =============================================================================
// 1b. General 128-bit uint4 Fallback Kernel (any K % 128 == 0, 16B-aligned)
//   - 1024-elem BF16 SMEM X staging (20 KB at BM=8), LOP3+HSUB2 decode, 0 spills!
// =============================================================================
template <int BM>
__device__ __forceinline__ void dot8_int4_bf16_bm_rn(
    uint32_t word,
    const uint4 sx[][INT4_TILE_LANES * INT4_U4_STRIDE_32],
    int u4_idx,
    float (&s0)[BM], float (&s1)[BM]) {
    const float2 w04 = unpack_int4_pair_to_float2(word);
    const float2 w15 = unpack_int4_pair_to_float2(word >> 4);
    const float2 w26 = unpack_int4_pair_to_float2(word >> 8);
    const float2 w37 = unpack_int4_pair_to_float2(word >> 12);

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        const uint4 xv = sx[m][u4_idx];
        const bf162* xp = reinterpret_cast<const bf162*>(&xv);
        const float2 f01 = __bfloat1622float2(xp[0]);
        const float2 f23 = __bfloat1622float2(xp[1]);
        const float2 f45 = __bfloat1622float2(xp[2]);
        const float2 f67 = __bfloat1622float2(xp[3]);
        s0[m] = __fmaf_rn(w04.x, f01.x, s0[m]);
        s1[m] = __fmaf_rn(w15.x, f01.y, s1[m]);
        s0[m] = __fmaf_rn(w26.x, f23.x, s0[m]);
        s1[m] = __fmaf_rn(w37.x, f23.y, s1[m]);
        s0[m] = __fmaf_rn(w04.y, f45.x, s0[m]);
        s1[m] = __fmaf_rn(w15.y, f45.y, s1[m]);
        s0[m] = __fmaf_rn(w26.y, f67.x, s0[m]);
        s1[m] = __fmaf_rn(w37.y, f67.y, s1[m]);
    }
}

template <int BM>
__device__ __forceinline__ void dot32_int4_bf16_bm_rn(
    const uint4& wreg,
    float scale,
    const uint4 sx[][INT4_TILE_LANES * INT4_U4_STRIDE_32],
    int lane_u4_base,
    float (&acc)[BM]) {
    float s0[BM], s1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        s0[m] = 0.f;
        s1[m] = 0.f;
    }

    dot8_int4_bf16_bm_rn<BM>(wreg.x, sx, lane_u4_base + 0, s0, s1);
    dot8_int4_bf16_bm_rn<BM>(wreg.y, sx, lane_u4_base + 1, s0, s1);
    dot8_int4_bf16_bm_rn<BM>(wreg.z, sx, lane_u4_base + 2, s0, s1);
    dot8_int4_bf16_bm_rn<BM>(wreg.w, sx, lane_u4_base + 3, s0, s1);

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        float sub = __fadd_rn(s0[m], s1[m]);
        acc[m] = __fmaf_rn(scale, sub, acc[m]);
    }
}

template <int BM, int NW>
__global__ void int4_lm_head_u4_tile_kernel(
    const bf16* __restrict__ x,
    const int32_t* __restrict__ w_q,
    const bf16* __restrict__ scales,
    bf16* __restrict__ o,
    int V, int out_stride, int compute_blocks, float fill_value,
    int K, int K_vec32, int num_groups, int num_tiles) {
    const int m_base = blockIdx.y * BM;
    if (static_cast<int>(blockIdx.x) >= compute_blocks) {
        fill_shortlist_tail_cta<BM, NW>(
            o, m_base, V, out_stride, static_cast<int>(blockIdx.x) - compute_blocks, fill_value);
        return;
    }

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row = static_cast<int>(blockIdx.x) * NW + warp;

    __shared__ uint4 sx[BM][INT4_TILE_LANES * INT4_U4_STRIDE_32];

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.f;

    const uint4* x_u4 = reinterpret_cast<const uint4*>(x + (size_t)m_base * K);
    const uint4* wq_u4 = reinterpret_cast<const uint4*>(w_q);
    const int total_u4 = K >> 3;
    const int lane_u4_base = lane * INT4_U4_STRIDE_32;

    for (int t = 0; t < num_tiles; ++t) {
        const int u4_base = t << 7;
        const int tile_u4 = (total_u4 - u4_base) < 128 ? (total_u4 - u4_base) : 128;
        for (int idx = tid; idx < tile_u4; idx += NW * 32) {
            const int chunk = idx >> 2;
            const int off = idx & 3;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                sx[m][chunk * INT4_U4_STRIDE_32 + off] =
                    ld_nc_u4(x_u4 + (size_t)m * total_u4 + u4_base + idx);
            }
        }
        __syncthreads();

        const int kv = (t << 5) + lane;
        if (row < V && kv < K_vec32) {
            const uint4 wreg = ld_cs_u4(wq_u4 + (size_t)row * K_vec32 + kv);
            const float sc = __bfloat162float(
                ld_cs_bf16(scales + (size_t)row * num_groups + (kv >> 2)));
            dot32_int4_bf16_bm_rn<BM>(wreg, sc, sx, lane_u4_base, acc);
        }

        if (t + 1 < num_tiles) {
            __syncthreads();
        }
    }

    if (row >= V) return;

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        float sum = warp_reduce_sum_rn(acc[m]);
        if (lane == 0) {
            o[(size_t)(m_base + m) * out_stride + row] = __float2bfloat16_rn(sum);
        }
    }
}

// Deterministic fixed-order Split-K reduction: sums sk = 0..SK-1 with __fadd_rn.
__global__ void int4_splitk_reduce_kernel(
    const float* __restrict__ partial,
    bf16* __restrict__ o,
    int M, int V, int out_stride, int SK, float fill_value) {
    const int m = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || col >= out_stride) return;
    if (col >= V) {
        o[(size_t)m * out_stride + col] = __float2bfloat16_rn(fill_value);
        return;
    }
    const size_t sk_stride = (size_t)M * V;
    const size_t base = (size_t)m * V + col;
    float total = 0.f;
    for (int sk = 0; sk < SK; ++sk) {
        total = __fadd_rn(total, partial[(size_t)sk * sk_stride + base]);
    }
    o[(size_t)m * out_stride + col] = __float2bfloat16_rn(total);
}

// =============================================================================
// 2. Per-Row FP8 (float8_e4m3fn) Packing & Forward Kernels
// =============================================================================

template <int NW>
__global__ void pack_fp8_lm_head_kernel(
    const bf16* __restrict__ w,
    uint8_t* __restrict__ w_fp8,
    float* __restrict__ scales,
    int V, int K) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row = blockIdx.x * NW + warp;
    if (row >= V) return;

    const bf16* wr = w + (size_t)row * K;
    uint8_t* out_r = w_fp8 + (size_t)row * K;

    const bool vec16 = ((K & 15) == 0)
                    && ((reinterpret_cast<uintptr_t>(wr) & 31u) == 0)
                    && ((reinterpret_cast<uintptr_t>(out_r) & 15u) == 0);

    float local_max = 0.f;
    if (vec16) {
        const u32x8* wr_v = reinterpret_cast<const u32x8*>(wr);
        const int K_vec16 = K >> 4;
        for (int k = lane; k < K_vec16; k += 32) {
            u32x8 v = ld_evf_u8(wr_v + k);
            const bf162* p = reinterpret_cast<const bf162*>(&v);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float2 f = __bfloat1622float2(p[i]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(wr[k])));
        }
    }

    float row_max = warp_reduce_max(local_max);
    float scale = fmaxf(row_max / 448.0f, 1e-7f);
    float inv_scale = 1.0f / scale;
    if (lane == 0) {
        scales[row] = scale;
    }

    if (vec16) {
        const u32x8* wr_v = reinterpret_cast<const u32x8*>(wr);
        uint4* out_v = reinterpret_cast<uint4*>(out_r);
        const int K_vec16 = K >> 4;
        for (int k = lane; k < K_vec16; k += 32) {
            u32x8 v = ld_evf_u8(wr_v + k);
            const bf162* p = reinterpret_cast<const bf162*>(&v);
            uint8_t bytes[16];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float2 f = __bfloat1622float2(p[i]);
                float a = fminf(fmaxf(f.x * inv_scale, -448.0f), 448.0f);
                float b = fminf(fmaxf(f.y * inv_scale, -448.0f), 448.0f);
                bytes[2 * i]     = static_cast<uint8_t>(__nv_cvt_float_to_fp8(a, __NV_SATFINITE, __NV_E4M3));
                bytes[2 * i + 1] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(b, __NV_SATFINITE, __NV_E4M3));
            }
            uint4 packed;
            memcpy(&packed, bytes, sizeof(packed));
            out_v[k] = packed;
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            float v = fminf(fmaxf(__bfloat162float(wr[k]) * inv_scale, -448.0f), 448.0f);
            out_r[k] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
        }
    }
}

// Exact hardware FP8-E4M3x2 -> BF16x2 conversion (via FP16x2 -> FP32x2 -> BF16x2):
// Every finite E4M3FN value in [-448, 448] is represented 100% exactly in both FP16
// and BF16, while keeping activations in native BF16 (0 FP16 activation overflow!).
__device__ __forceinline__ uint32_t fp8x2_to_bf162_u32(uint16_t raw2) {
    const __half2_raw hraw = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    const float2 f = __half22float2(static_cast<__half2>(hraw));
    const bf162 b = __float22bfloat162_rn(f);
    uint32_t out;
    memcpy(&out, &b, sizeof(out));
    return out;
}

__device__ __forceinline__ void mma4_fp8_u4_bf16_u8(
    float& d0, float& d1, float& d2, float& d3,
    const uint4& w0, const uint4& w1, const u32x8& xr) {
    mma_m16n8k16_bf16(
        d0, d1, d2, d3,
        fp8x2_to_bf162_u32(static_cast<uint16_t>(w0.x & 0xFFFFu)),
        fp8x2_to_bf162_u32(static_cast<uint16_t>(w1.x & 0xFFFFu)),
        fp8x2_to_bf162_u32(static_cast<uint16_t>(w0.x >> 16)),
        fp8x2_to_bf162_u32(static_cast<uint16_t>(w1.x >> 16)),
        xr.lo.x, xr.lo.y);
    mma_m16n8k16_bf16(
        d0, d1, d2, d3,
        fp8x2_to_bf162_u32(static_cast<uint16_t>(w0.y & 0xFFFFu)),
        fp8x2_to_bf162_u32(static_cast<uint16_t>(w1.y & 0xFFFFu)),
        fp8x2_to_bf162_u32(static_cast<uint16_t>(w0.y >> 16)),
        fp8x2_to_bf162_u32(static_cast<uint16_t>(w1.y >> 16)),
        xr.lo.z, xr.lo.w);
    mma_m16n8k16_bf16(
        d0, d1, d2, d3,
        fp8x2_to_bf162_u32(static_cast<uint16_t>(w0.z & 0xFFFFu)),
        fp8x2_to_bf162_u32(static_cast<uint16_t>(w1.z & 0xFFFFu)),
        fp8x2_to_bf162_u32(static_cast<uint16_t>(w0.z >> 16)),
        fp8x2_to_bf162_u32(static_cast<uint16_t>(w1.z >> 16)),
        xr.hi.x, xr.hi.y);
    mma_m16n8k16_bf16(
        d0, d1, d2, d3,
        fp8x2_to_bf162_u32(static_cast<uint16_t>(w0.w & 0xFFFFu)),
        fp8x2_to_bf162_u32(static_cast<uint16_t>(w1.w & 0xFFFFu)),
        fp8x2_to_bf162_u32(static_cast<uint16_t>(w0.w >> 16)),
        fp8x2_to_bf162_u32(static_cast<uint16_t>(w1.w >> 16)),
        xr.hi.z, xr.hi.w);
}

// =============================================================================
// 2a. Blackwell 256-bit Cooperative-K Tensor Core Per-Row FP8 Kernel (K % 128 == 0)
//   - 1 CTA = 16 output rows, NW_K warps cooperate on K (128-FP8 = 128B full
//     cache-line chunks per warp iter), handling M = 1..8 in ONE pass (and M > 8
//     via blockIdx.y) with 0 register spills and <= 4 KB SMEM!
//   - row_scales[row] is applied ONCE at epilogue (or after deterministic Split-K
//     reduction), never inside the K loop.
// =============================================================================
template <int NW_K, bool WRITE_PARTIAL>
__global__ void fp8_row_tc256_coop_kernel(
    const bf16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    bf16* __restrict__ o,
    float* __restrict__ partial,
    int M_total, int m_offset,
    int N, int K, int SK) {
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

    const int K_vec32 = K >> 5;   // u32x8 = 32 FP8 weights (32 bytes)
    const int K_x_u8  = K >> 4;   // u32x8 = 16 BF16 activations (32 bytes)
    const int k_chunks = K >> 7;  // 128-FP8 chunks (4 lanes * 32B = 128B full cache line!)

    const int sk = WRITE_PARTIAL ? static_cast<int>(blockIdx.z) : 0;
    const int c_start = WRITE_PARTIAL ? ((k_chunks * sk) / SK) : 0;
    const int c_end   = WRITE_PARTIAL ? ((k_chunks * (sk + 1)) / SK) : k_chunks;

    const u32x8* x_u8  = reinterpret_cast<const u32x8*>(x) + (size_t)(m_base + g) * K_x_u8;
    const u32x8* w0_u8 = reinterpret_cast<const u32x8*>(w_fp8) + (size_t)row0 * K_vec32;
    const u32x8* w1_u8 = reinterpret_cast<const u32x8*>(w_fp8) + (size_t)row1 * K_vec32;

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

    for (int c = c_start + warp; c < c_end; c += NW_K) {
        const int kv = (c << 2) + t;
        u32x8 w0, w1;
        if (v0) {
            w0 = ld_evf_u8(w0_u8 + kv);
        } else {
            w0.lo = make_uint4(0, 0, 0, 0);
            w0.hi = w0.lo;
        }
        if (v1) {
            w1 = ld_evf_u8(w1_u8 + kv);
        } else {
            w1.lo = make_uint4(0, 0, 0, 0);
            w1.hi = w1.lo;
        }

        u32x8 xr;
        if (xm_valid) {
            xr = ld_nc_u8(x_u8 + (kv << 1));
        } else {
            xr.lo = make_uint4(0, 0, 0, 0);
            xr.hi = xr.lo;
        }
        mma4_fp8_u4_bf16_u8(d0, d1, d2, d3, w0.lo, w1.lo, xr);

        if (xm_valid) {
            xr = ld_nc_u8(x_u8 + (kv << 1) + 1);
        } else {
            xr.lo = make_uint4(0, 0, 0, 0);
            xr.hi = xr.lo;
        }
        mma4_fp8_u4_bf16_u8(d0, d1, d2, d3, w0.hi, w1.hi, xr);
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
        const float s0 = v0 ? __ldg(row_scales + row0) : 0.f;
        const float s1 = v1 ? __ldg(row_scales + row1) : 0.f;
        if (v0) {
            if (m0 < M_total) o[(size_t)m0 * N + row0] = __float2bfloat16_rn(__fmul_rn(d0, s0));
            if (m1 < M_total) o[(size_t)m1 * N + row0] = __float2bfloat16_rn(__fmul_rn(d1, s0));
        }
        if (v1) {
            if (m0 < M_total) o[(size_t)m0 * N + row1] = __float2bfloat16_rn(__fmul_rn(d2, s1));
            if (m1 < M_total) o[(size_t)m1 * N + row1] = __float2bfloat16_rn(__fmul_rn(d3, s1));
        }
    }
}

// =============================================================================
// 2b. General 128-bit Tensor Core Per-Row FP8 Kernel (any K % 64 == 0, 16B-aligned)
//   - 1 CTA = 16 output rows, NW_K warps cooperate on K (64-FP8 = 64B chunks),
//     handling M = 1..8 in ONE pass (and M > 8 via blockIdx.y) with 0 spills!
// =============================================================================
template <int NW_K>
__global__ void fp8_row_tc128_coop_kernel(
    const bf16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    bf16* __restrict__ o,
    int M_total, int m_offset,
    int N, int K) {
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

    const int K_vec16 = K >> 4;   // uint4 = 16 FP8 weights (16 bytes)
    const int K_x_u4  = K >> 3;   // uint4 = 8 BF16 activations (16 bytes)
    const int k_chunks = K >> 6;  // 64-FP8 chunks (4 lanes * 16B = 64B)

    const uint4* x_u4  = reinterpret_cast<const uint4*>(x) + (size_t)(m_base + g) * K_x_u4;
    const uint4* w0_u4 = reinterpret_cast<const uint4*>(w_fp8) + (size_t)row0 * K_vec16;
    const uint4* w1_u4 = reinterpret_cast<const uint4*>(w_fp8) + (size_t)row1 * K_vec16;

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

    for (int c = warp; c < k_chunks; c += NW_K) {
        const int kv = (c << 2) + t;
        const uint4 w0 = v0 ? ld_cs_u4(w0_u4 + kv) : make_uint4(0, 0, 0, 0);
        const uint4 w1 = v1 ? ld_cs_u4(w1_u4 + kv) : make_uint4(0, 0, 0, 0);
        u32x8 xr;
        if (xm_valid) {
            xr.lo = ld_nc_u4(x_u4 + (kv << 1));
            xr.hi = ld_nc_u4(x_u4 + (kv << 1) + 1);
        } else {
            xr.lo = make_uint4(0, 0, 0, 0);
            xr.hi = xr.lo;
        }
        mma4_fp8_u4_bf16_u8(d0, d1, d2, d3, w0, w1, xr);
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
    const float s0 = v0 ? __ldg(row_scales + row0) : 0.f;
    const float s1 = v1 ? __ldg(row_scales + row1) : 0.f;
    if (v0) {
        if (m0 < M_total) o[(size_t)m0 * N + row0] = __float2bfloat16_rn(__fmul_rn(d0, s0));
        if (m1 < M_total) o[(size_t)m1 * N + row0] = __float2bfloat16_rn(__fmul_rn(d1, s0));
    }
    if (v1) {
        if (m0 < M_total) o[(size_t)m0 * N + row1] = __float2bfloat16_rn(__fmul_rn(d2, s1));
        if (m1 < M_total) o[(size_t)m1 * N + row1] = __float2bfloat16_rn(__fmul_rn(d3, s1));
    }
}

// Deterministic fixed-order Split-K reduction with single epilogue row_scales multiply.
__global__ void fp8_row_splitk_reduce_kernel(
    const float* __restrict__ partial,
    const float* __restrict__ row_scales,
    bf16* __restrict__ o,
    int M_total, int m_offset, int N, int SK) {
    const int m = m_offset + static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
                  + static_cast<int>(threadIdx.x);
    if (m >= M_total || col >= N) return;
    const size_t sk_stride = (size_t)M_total * N;
    const size_t base = (size_t)m * N + col;
    float total = 0.f;
    for (int sk = 0; sk < SK; ++sk) {
        total = __fadd_rn(total, partial[(size_t)sk * sk_stride + base]);
    }
    const float s = __ldg(row_scales + col);
    o[base] = __float2bfloat16_rn(__fmul_rn(total, s));
}

template <int BM, int NW>
__global__ void fp8_lm_head_scalar_kernel(
    const bf16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ scales,
    bf16* __restrict__ o,
    int V, int K) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int m_base = blockIdx.y * BM;
    const int row = blockIdx.x * NW + warp;
    if (row >= V) return;

    const uint8_t* wr = w_fp8 + (size_t)row * K;
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.f;

    for (int k = lane; k < K; k += 32) {
        __half h = static_cast<__half>(__nv_cvt_fp8_to_halfraw(
            static_cast<__nv_fp8_storage_t>(wr[k]), __NV_E4M3));
        float wf = __half2float(h);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float xf = __bfloat162float(x[(size_t)(m_base + m) * K + k]);
            acc[m] = __fmaf_rn(wf, xf, acc[m]);
        }
    }

    const float s = (lane == 0) ? __ldg(scales + row) : 0.f;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        float sum = warp_reduce_sum_rn(acc[m]);
        if (lane == 0) {
            o[(size_t)(m_base + m) * V + row] = __float2bfloat16_rn(__fmul_rn(sum, s));
        }
    }
}

// =============================================================================
// Host Entrypoints (Zero static scratch, 100% CUDA-graph safe, M-invariant)
// =============================================================================

std::tuple<torch::Tensor, torch::Tensor> pack_int4_lm_head_cuda(torch::Tensor w) {
    TORCH_CHECK(w.is_cuda(), "pack_int4_lm_head: w must be a CUDA tensor");
    TORCH_CHECK(w.scalar_type() == torch::kBFloat16, "pack_int4_lm_head: w must be bfloat16");
    TORCH_CHECK(w.dim() == 2, "pack_int4_lm_head: w must be 2D [V, K]");
    TORCH_CHECK(w.is_contiguous(), "pack_int4_lm_head: w must be contiguous");
    const int64_t V = w.size(0);
    const int64_t K = w.size(1);
    TORCH_CHECK(K > 0 && (K % 128) == 0, "pack_int4_lm_head: K must be a positive multiple of 128");

    const int64_t num_groups = K >> 7;
    auto w_q = torch::empty({V, K >> 3}, w.options().dtype(torch::kInt32));
    auto scales = torch::empty({V, num_groups}, w.options().dtype(torch::kBFloat16));
    if (V == 0) {
        return std::make_tuple(w_q, scales);
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int NW = 8;
    dim3 grid(static_cast<unsigned int>((V + NW - 1) / NW),
              static_cast<unsigned int>(num_groups));
    pack_int4_lm_head_kernel<NW><<<grid, NW * 32, 0, stream>>>(
        reinterpret_cast<const bf16*>(w.data_ptr()),
        w_q.data_ptr<int32_t>(),
        reinterpret_cast<bf16*>(scales.data_ptr()),
        static_cast<int>(V), static_cast<int>(K), static_cast<int>(num_groups));
    return std::make_tuple(w_q, scales);
}

enum class Int4DispatchMode : int {
    TC256_NW2        = 0,
    TC256_NW4        = 1,
    TC256_NW8        = 2,
    TC256_SPLITK_NW4 = 3,
    TC256_SPLITK_NW8 = 4,
    U4_NW4           = 5,
    U4_NW8           = 6,
};

struct Int4Plan {
    Int4DispatchMode mode;
    int split_k;
};

// Dispatch depends ONLY on (V, K, sm_count, align32, has_tail) — NEVER on M!
static inline Int4Plan select_int4_plan(
    int V, int K, int sm_count, bool align32, bool has_tail) {
    if ((K & 255) == 0 && align32 && V > 0) {
        const int num_pairs = K >> 8;
        if (sm_count > 64) {
            // 188-SM RTX PRO 6000 (sm_120)
            if (V > 4096) {
                if (num_pairs >= 4) return {Int4DispatchMode::TC256_NW4, 1};
                return {Int4DispatchMode::TC256_NW2, 1};
            }
            if (K >= 4096 && !has_tail) {
                if ((num_pairs % 5) == 0 && num_pairs >= 20) {
                    // fc [2048, 10240]: 40 pairs -> 5 splits x 8 pairs (NW_K=4)
                    return {Int4DispatchMode::TC256_SPLITK_NW4, 5};
                }
                if ((num_pairs % 3) == 0 && num_pairs >= 24) {
                    // down_proj [2048, 6144]: 24 pairs -> 3 splits x 8 pairs (NW_K=8)
                    return {Int4DispatchMode::TC256_SPLITK_NW8, 3};
                }
                if (num_pairs >= 16) {
                    return {Int4DispatchMode::TC256_SPLITK_NW4, 4};
                }
            }
            if (num_pairs >= 8) return {Int4DispatchMode::TC256_NW8, 1};
            if (num_pairs >= 4) return {Int4DispatchMode::TC256_NW4, 1};
            return {Int4DispatchMode::TC256_NW2, 1};
        } else {
            // 48-SM DGX Spark GB10 (sm_121): single-kernel cooperative-K, zero Split-K overhead
            if (V >= 8192) {
                if (num_pairs >= 4) return {Int4DispatchMode::TC256_NW4, 1};
                return {Int4DispatchMode::TC256_NW2, 1};
            }
            if (K >= 4096 && num_pairs >= 8) {
                return {Int4DispatchMode::TC256_NW8, 1};
            }
            if (num_pairs >= 4) return {Int4DispatchMode::TC256_NW4, 1};
            return {Int4DispatchMode::TC256_NW2, 1};
        }
    }
    // General K % 128 == 0 (e.g. K=128, 2176) or 16B-only aligned w_q
    return {(V <= 4096) ? Int4DispatchMode::U4_NW4 : Int4DispatchMode::U4_NW8, 1};
}

template <int NW_K, bool WRITE_PARTIAL>
static inline void launch_int4_tc256(
    const bf16* x, const int32_t* w_q, const bf16* scales, bf16* o, float* partial,
    int M_total, int m_offset, int grid_y, int V, int out_stride, float fill_value,
    int K, int SK, cudaStream_t stream) {
    constexpr int FILL_ELEMS_PER_CTA = NW_K * 32 * 8 * INT4_FILL_ITERS;
    const int compute_blocks = (V + 15) >> 4;
    const int tail_V = (!WRITE_PARTIAL && out_stride > V) ? (out_stride - V) : 0;
    const int fill_blocks = (tail_V > 0) ? ((tail_V + FILL_ELEMS_PER_CTA - 1) / FILL_ELEMS_PER_CTA) : 0;
    dim3 grid(static_cast<unsigned int>(compute_blocks + fill_blocks),
              static_cast<unsigned int>(grid_y),
              static_cast<unsigned int>(WRITE_PARTIAL ? SK : 1));
    int4_tc256_coop_kernel<NW_K, WRITE_PARTIAL><<<grid, NW_K * 32, 0, stream>>>(
        x, w_q, scales, o, partial, M_total, m_offset, V, out_stride,
        compute_blocks, fill_value, K, SK);
}

template <int BM, int NW>
static inline void launch_int4_u4_fallback(
    const bf16* x, const int32_t* w_q, const bf16* scales, bf16* o,
    int grid_y, int V, int out_stride, float fill_value, int K, cudaStream_t stream) {
    constexpr int FILL_ELEMS_PER_CTA = NW * 32 * 8 * INT4_FILL_ITERS;
    const int K_vec32 = K >> 5;
    const int num_groups = K >> 7;
    const int num_tiles = (K + 1023) >> 10;
    const int compute_blocks = (V > 0) ? ((V + NW - 1) / NW) : 0;
    const int tail_V = (out_stride > V) ? (out_stride - V) : 0;
    const int fill_blocks = (tail_V > 0) ? ((tail_V + FILL_ELEMS_PER_CTA - 1) / FILL_ELEMS_PER_CTA) : 0;
    dim3 grid(static_cast<unsigned int>(compute_blocks + fill_blocks),
              static_cast<unsigned int>(grid_y));
    int4_lm_head_u4_tile_kernel<BM, NW><<<grid, NW * 32, 0, stream>>>(
        x, w_q, scales, o, V, out_stride, compute_blocks, fill_value,
        K, K_vec32, num_groups, num_tiles);
}

template <int BM>
static inline void launch_int4_u4_chunk(
    Int4DispatchMode mode,
    const bf16* x, const int32_t* w_q, const bf16* scales, bf16* o,
    int grid_y, int V, int out_stride, float fill_value, int K, cudaStream_t stream) {
    if (mode == Int4DispatchMode::U4_NW4) {
        launch_int4_u4_fallback<BM, 4>(x, w_q, scales, o, grid_y, V, out_stride, fill_value, K, stream);
    } else {
        launch_int4_u4_fallback<BM, 8>(x, w_q, scales, o, grid_y, V, out_stride, fill_value, K, stream);
    }
}

inline torch::Tensor int4_lm_head_impl(
    torch::Tensor x,
    torch::Tensor w_q,
    torch::Tensor scales,
    int64_t full_V,
    float fill_value,
    const char* fn_name) {
    TORCH_CHECK(x.is_cuda() && w_q.is_cuda() && scales.is_cuda(),
                fn_name, ": all inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16,
                fn_name, ": x must be bfloat16");
    TORCH_CHECK(w_q.scalar_type() == torch::kInt32 || w_q.scalar_type() == torch::kUInt8,
                fn_name, ": w_q must be int32 [V, K/8] or uint8 [V, K/2]");
    TORCH_CHECK(scales.scalar_type() == torch::kBFloat16,
                fn_name, ": scales must be bfloat16");
    TORCH_CHECK(x.dim() == 2 && w_q.dim() == 2 && scales.dim() == 2,
                fn_name, ": expected 2D tensors");
    TORCH_CHECK(x.is_contiguous() && w_q.is_contiguous() && scales.is_contiguous(),
                fn_name, ": all inputs must be contiguous");

    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    const int64_t V = w_q.size(0);
    TORCH_CHECK(K > 0 && (K % 128) == 0,
                fn_name, ": K must be a positive multiple of 128");
    if (w_q.scalar_type() == torch::kInt32) {
        TORCH_CHECK(w_q.size(1) == (K >> 3),
                    fn_name, ": int32 w_q.size(1) must equal K / 8");
    } else {
        TORCH_CHECK(w_q.size(1) == (K >> 1),
                    fn_name, ": uint8 w_q.size(1) must equal K / 2");
    }
    TORCH_CHECK(scales.size(0) == V && scales.size(1) == (K >> 7),
                fn_name, ": scales shape must be [V, K / 128]");
    TORCH_CHECK(full_V >= V && full_V >= 0,
                fn_name, ": full_V must be >= w_q.size(0)");
    if (V > 0) {
        TORCH_CHECK((reinterpret_cast<uintptr_t>(w_q.data_ptr()) & 15u) == 0,
                    fn_name, ": w_q must be at least 16-byte aligned");
    }
    if (M > 0) {
        TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0,
                    fn_name, ": x must be at least 16-byte aligned");
    }

    if (M == 0 || full_V == 0) {
        return torch::empty({M, full_V}, x.options());
    }

    auto o = torch::empty({M, full_V}, x.options());
    auto stream = at::cuda::getCurrentCUDAStream();

    const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
    const int32_t* wqp = reinterpret_cast<const int32_t*>(w_q.data_ptr());
    const bf16* sp = reinterpret_cast<const bf16*>(scales.data_ptr());
    bf16* op = reinterpret_cast<bf16*>(o.data_ptr());

    const int sm_count = get_device_sm_count(x.device().index());
    const bool align32 = ((reinterpret_cast<uintptr_t>(xp) & 31u) == 0)
                      && ((V == 0) || ((reinterpret_cast<uintptr_t>(w_q.data_ptr()) & 31u) == 0));
    const bool has_tail = (full_V > V);
    const Int4Plan plan = select_int4_plan(
        static_cast<int>(V), static_cast<int>(K), sm_count, align32, has_tail);

    const bool is_tc = (plan.mode != Int4DispatchMode::U4_NW4 && plan.mode != Int4DispatchMode::U4_NW8);

    if (is_tc) {
        // Zero static buffers: small per-call FP32 workspace only when Split-K is active.
        torch::Tensor partial_buf;
        float* partial_ptr = nullptr;
        if (plan.split_k > 1) {
            partial_buf = torch::empty(
                {plan.split_k, M, V}, x.options().dtype(torch::kFloat32));
            partial_ptr = partial_buf.data_ptr<float>();
        }

        constexpr int64_t MAX_GRID_Y = 65535;
        int64_t m_off = 0;
        while (m_off < M) {
            const int64_t rem = M - m_off;
            const int64_t gy = std::min<int64_t>((rem + 7) >> 3, MAX_GRID_Y);
            switch (plan.mode) {
                case Int4DispatchMode::TC256_NW2:
                    launch_int4_tc256<2, false>(
                        xp, wqp, sp, op, nullptr, static_cast<int>(M), static_cast<int>(m_off),
                        static_cast<int>(gy), static_cast<int>(V), static_cast<int>(full_V),
                        fill_value, static_cast<int>(K), 1, stream);
                    break;
                case Int4DispatchMode::TC256_NW4:
                    launch_int4_tc256<4, false>(
                        xp, wqp, sp, op, nullptr, static_cast<int>(M), static_cast<int>(m_off),
                        static_cast<int>(gy), static_cast<int>(V), static_cast<int>(full_V),
                        fill_value, static_cast<int>(K), 1, stream);
                    break;
                case Int4DispatchMode::TC256_NW8:
                    launch_int4_tc256<8, false>(
                        xp, wqp, sp, op, nullptr, static_cast<int>(M), static_cast<int>(m_off),
                        static_cast<int>(gy), static_cast<int>(V), static_cast<int>(full_V),
                        fill_value, static_cast<int>(K), 1, stream);
                    break;
                case Int4DispatchMode::TC256_SPLITK_NW4:
                    launch_int4_tc256<4, true>(
                        xp, wqp, sp, op, partial_ptr, static_cast<int>(M), static_cast<int>(m_off),
                        static_cast<int>(gy), static_cast<int>(V), static_cast<int>(full_V),
                        fill_value, static_cast<int>(K), plan.split_k, stream);
                    break;
                case Int4DispatchMode::TC256_SPLITK_NW8:
                    launch_int4_tc256<8, true>(
                        xp, wqp, sp, op, partial_ptr, static_cast<int>(M), static_cast<int>(m_off),
                        static_cast<int>(gy), static_cast<int>(V), static_cast<int>(full_V),
                        fill_value, static_cast<int>(K), plan.split_k, stream);
                    break;
                default:
                    break;
            }
            m_off += gy * 8;
        }

        if (plan.split_k > 1) {
            constexpr int RTHREADS = 128;
            dim3 rgrid(static_cast<unsigned int>((full_V + RTHREADS - 1) / RTHREADS),
                       static_cast<unsigned int>(M));
            int4_splitk_reduce_kernel<<<rgrid, RTHREADS, 0, stream>>>(
                partial_ptr, op, static_cast<int>(M), static_cast<int>(V),
                static_cast<int>(full_V), plan.split_k, fill_value);
        }
        return o;
    }

    // General K % 128 == 0 fallback path (BM in 1..8 single-pass)
    constexpr int64_t MAX_GRID_Y = 65535;
    int64_t m_off = 0;
    while (m_off < M) {
        const int64_t rem = M - m_off;
        const bf16* x_cur = xp + static_cast<size_t>(m_off) * K;
        bf16* o_cur = op + static_cast<size_t>(m_off) * full_V;
        if (rem >= 8) {
            const int64_t chunks = std::min<int64_t>(rem / 8, MAX_GRID_Y);
            launch_int4_u4_chunk<8>(
                plan.mode, x_cur, wqp, sp, o_cur, static_cast<int>(chunks),
                static_cast<int>(V), static_cast<int>(full_V), fill_value,
                static_cast<int>(K), stream);
            m_off += chunks * 8;
        } else {
            switch (rem) {
                case 7:
                    launch_int4_u4_chunk<7>(plan.mode, x_cur, wqp, sp, o_cur, 1, static_cast<int>(V), static_cast<int>(full_V), fill_value, static_cast<int>(K), stream);
                    break;
                case 6:
                    launch_int4_u4_chunk<6>(plan.mode, x_cur, wqp, sp, o_cur, 1, static_cast<int>(V), static_cast<int>(full_V), fill_value, static_cast<int>(K), stream);
                    break;
                case 5:
                    launch_int4_u4_chunk<5>(plan.mode, x_cur, wqp, sp, o_cur, 1, static_cast<int>(V), static_cast<int>(full_V), fill_value, static_cast<int>(K), stream);
                    break;
                case 4:
                    launch_int4_u4_chunk<4>(plan.mode, x_cur, wqp, sp, o_cur, 1, static_cast<int>(V), static_cast<int>(full_V), fill_value, static_cast<int>(K), stream);
                    break;
                case 3:
                    launch_int4_u4_chunk<3>(plan.mode, x_cur, wqp, sp, o_cur, 1, static_cast<int>(V), static_cast<int>(full_V), fill_value, static_cast<int>(K), stream);
                    break;
                case 2:
                    launch_int4_u4_chunk<2>(plan.mode, x_cur, wqp, sp, o_cur, 1, static_cast<int>(V), static_cast<int>(full_V), fill_value, static_cast<int>(K), stream);
                    break;
                default:
                    launch_int4_u4_chunk<1>(plan.mode, x_cur, wqp, sp, o_cur, 1, static_cast<int>(V), static_cast<int>(full_V), fill_value, static_cast<int>(K), stream);
                    break;
            }
            m_off += rem;
        }
    }
    return o;
}

torch::Tensor int4_lm_head_forward_cuda(
    torch::Tensor x, torch::Tensor w_q, torch::Tensor scales) {
    return int4_lm_head_impl(x, w_q, scales, w_q.size(0), -1e4f, "int4_lm_head_forward");
}

torch::Tensor int4_shortlist_lm_head_forward_cuda(
    torch::Tensor x,
    torch::Tensor w_q_sub,
    torch::Tensor scales_sub,
    int64_t full_V,
    double fill_value = -1e4) {
    return int4_lm_head_impl(
        x, w_q_sub, scales_sub, full_V, static_cast<float>(fill_value),
        "int4_shortlist_lm_head_forward");
}

std::tuple<torch::Tensor, torch::Tensor> pack_fp8_lm_head_cuda(torch::Tensor w) {
    TORCH_CHECK(w.is_cuda(), "pack_fp8_lm_head: w must be a CUDA tensor");
    TORCH_CHECK(w.scalar_type() == torch::kBFloat16, "pack_fp8_lm_head: w must be bfloat16");
    TORCH_CHECK(w.dim() == 2, "pack_fp8_lm_head: w must be 2D [V, K]");
    TORCH_CHECK(w.is_contiguous(), "pack_fp8_lm_head: w must be contiguous");

    const int64_t V = w.size(0);
    const int64_t K = w.size(1);
    auto w_fp8 = torch::empty({V, K}, w.options().dtype(torch::kFloat8_e4m3fn));
    auto scales = torch::empty({V}, w.options().dtype(torch::kFloat32));
    if (V == 0 || K == 0) {
        if (V > 0) scales.fill_(1e-7f);
        return std::make_tuple(w_fp8, scales);
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int NW = 8;
    dim3 grid(static_cast<unsigned int>((V + NW - 1) / NW));
    pack_fp8_lm_head_kernel<NW><<<grid, NW * 32, 0, stream>>>(
        reinterpret_cast<const bf16*>(w.data_ptr()),
        reinterpret_cast<uint8_t*>(w_fp8.data_ptr()),
        scales.data_ptr<float>(),
        static_cast<int>(V), static_cast<int>(K));
    return std::make_tuple(w_fp8, scales);
}

enum class Fp8RowDispatchMode : int {
    TC256_NW2        = 0,
    TC256_NW4        = 1,
    TC256_NW8        = 2,
    TC256_SPLITK_NW4 = 3,
    TC256_SPLITK_NW8 = 4,
    TC128_NW2        = 5,
    TC128_NW4        = 6,
    SCALAR_NW8       = 7,
};

struct Fp8RowPlan {
    Fp8RowDispatchMode mode;
    int split_k;
};

// Dispatch depends ONLY on (N, K, sm_count, align32, align16) — NEVER on M!
// Tuned via cold-L2 CUDA-graph sweeps across all 9 Qwen4 dense shapes on both
// 188-SM RTX PRO 6000 (sm_120) and 48-SM DGX Spark GB10 (sm_121).
static inline Fp8RowPlan select_fp8_row_plan(
    int N, int K, int sm_count, bool align32, bool align16) {
    if ((K & 127) == 0 && align32 && N > 0) {
        const int k_chunks = K >> 7;  // 128-FP8 (128B full cache line) chunks
        if (sm_count > 64) {
            // 188-SM RTX PRO 6000 (sm_120)
            if (N <= 512 && K >= 4096 && k_chunks >= 16) {
                // hc_mix_down [256, 8192]: 64 chunks -> Split-K=8 x NW_K=8 (128 CTAs x 8 warps)
                const int sk = (k_chunks >= 64) ? 8
                             : ((k_chunks % 5) == 0 && k_chunks >= 20) ? 5
                             : (k_chunks >= 32) ? 4
                             : ((k_chunks % 3) == 0 && k_chunks >= 24) ? 3
                             : 2;
                return {Fp8RowDispatchMode::TC256_SPLITK_NW8, sk};
            }
            if (N >= 10240) {
                // lm_head [248320, 2048] (1,529 GB/s) & q_proj/in_proj_z [12288, 2048] (1,343 GB/s)
                return {(k_chunks >= 4) ? Fp8RowDispatchMode::TC256_NW4
                                        : Fp8RowDispatchMode::TC256_NW2, 1};
            }
            if (k_chunks >= 8) {
                // in_proj_qkv [8192, 2048], out_proj [2048, 4096], kv/shared_gu [1024, 2048],
                // router [256, 2048]
                return {Fp8RowDispatchMode::TC256_NW8, 1};
            }
            if (k_chunks >= 4) {
                // shared_down [2048, 512]
                return {Fp8RowDispatchMode::TC256_NW4, 1};
            }
            // hc_mix_up [8192, 256] & K = 128
            return {Fp8RowDispatchMode::TC256_NW2, 1};
        } else {
            // 48-SM DGX Spark GB10 (sm_121): NW_K=8 maximizes LPDDR5X row-buffer locality (257 GB/s!)
            if (N <= 512 && K >= 4096 && k_chunks >= 16) {
                // hc_mix_down [256, 8192]: Split-K=4 x NW_K=8 (64 CTAs on 48 SMs)
                const int sk = (k_chunks >= 32) ? 4 : 2;
                return {Fp8RowDispatchMode::TC256_SPLITK_NW8, sk};
            }
            if (k_chunks >= 8) {
                return {Fp8RowDispatchMode::TC256_NW8, 1};
            }
            if (k_chunks >= 4) {
                return {Fp8RowDispatchMode::TC256_NW4, 1};
            }
            return {Fp8RowDispatchMode::TC256_NW2, 1};
        }
    }
    if ((K & 63) == 0 && align16 && N > 0) {
        const int k_chunks64 = K >> 6;
        return {(k_chunks64 >= 4) ? Fp8RowDispatchMode::TC128_NW4
                                  : Fp8RowDispatchMode::TC128_NW2, 1};
    }
    return {Fp8RowDispatchMode::SCALAR_NW8, 1};
}

template <int NW_K, bool WRITE_PARTIAL>
static inline void launch_fp8_row_tc256(
    const bf16* x, const uint8_t* w_fp8, const float* row_scales,
    bf16* o, float* partial,
    int M_total, int m_offset, int grid_y, int N, int K, int SK,
    cudaStream_t stream) {
    const int blocks_x = (N + 15) >> 4;
    dim3 grid(static_cast<unsigned int>(blocks_x),
              static_cast<unsigned int>(grid_y),
              static_cast<unsigned int>(WRITE_PARTIAL ? SK : 1));
    fp8_row_tc256_coop_kernel<NW_K, WRITE_PARTIAL><<<grid, NW_K * 32, 0, stream>>>(
        x, w_fp8, row_scales, o, partial, M_total, m_offset, N, K, SK);
}

template <int NW_K>
static inline void launch_fp8_row_tc128(
    const bf16* x, const uint8_t* w_fp8, const float* row_scales, bf16* o,
    int M_total, int m_offset, int grid_y, int N, int K, cudaStream_t stream) {
    const int blocks_x = (N + 15) >> 4;
    dim3 grid(static_cast<unsigned int>(blocks_x),
              static_cast<unsigned int>(grid_y));
    fp8_row_tc128_coop_kernel<NW_K><<<grid, NW_K * 32, 0, stream>>>(
        x, w_fp8, row_scales, o, M_total, m_offset, N, K);
}

template <int BM>
static inline void launch_fp8_scalar_chunk(
    const bf16* x, const uint8_t* w_fp8, const float* scales, bf16* o,
    int grid_y, int N, int K, cudaStream_t stream) {
    constexpr int NW = 8;
    dim3 grid(static_cast<unsigned int>((N + NW - 1) / NW),
              static_cast<unsigned int>(grid_y));
    fp8_lm_head_scalar_kernel<BM, NW><<<grid, NW * 32, 0, stream>>>(
        x, w_fp8, scales, o, N, K);
}

inline torch::Tensor fp8_row_linear_impl(
    torch::Tensor x,
    torch::Tensor w_fp8,
    torch::Tensor row_scales,
    const char* fn_name) {
    TORCH_CHECK(x.is_cuda() && w_fp8.is_cuda() && row_scales.is_cuda(),
                fn_name, ": all inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16,
                fn_name, ": x must be bfloat16");
    TORCH_CHECK(w_fp8.scalar_type() == torch::kFloat8_e4m3fn || w_fp8.scalar_type() == torch::kUInt8,
                fn_name, ": w_fp8 must be float8_e4m3fn or uint8");
    TORCH_CHECK(row_scales.scalar_type() == torch::kFloat32,
                fn_name, ": row_scales must be float32");
    TORCH_CHECK(x.dim() == 2 && w_fp8.dim() == 2 && row_scales.dim() == 1,
                fn_name, ": expected 2D x/w_fp8 and 1D row_scales");
    TORCH_CHECK(x.is_contiguous() && w_fp8.is_contiguous() && row_scales.is_contiguous(),
                fn_name, ": all inputs must be contiguous");

    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    const int64_t N = w_fp8.size(0);
    TORCH_CHECK(w_fp8.size(1) == K, fn_name, ": K dimension mismatch");
    TORCH_CHECK(row_scales.size(0) == N, fn_name, ": row_scales size must equal N");

    if (M == 0 || N == 0) {
        return torch::empty({M, N}, x.options());
    }
    if (K == 0) {
        return torch::zeros({M, N}, x.options());
    }

    auto o = torch::empty({M, N}, x.options());
    auto stream = at::cuda::getCurrentCUDAStream();

    const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
    const uint8_t* wp = reinterpret_cast<const uint8_t*>(w_fp8.data_ptr());
    const float* sp = row_scales.data_ptr<float>();
    bf16* op = reinterpret_cast<bf16*>(o.data_ptr());

    const int sm_count = get_device_sm_count(x.device().index());
    const bool align32 = ((reinterpret_cast<uintptr_t>(xp) & 31u) == 0)
                      && ((reinterpret_cast<uintptr_t>(wp) & 31u) == 0);
    const bool align16 = ((reinterpret_cast<uintptr_t>(xp) & 15u) == 0)
                      && ((reinterpret_cast<uintptr_t>(wp) & 15u) == 0);
    const Fp8RowPlan plan = select_fp8_row_plan(
        static_cast<int>(N), static_cast<int>(K), sm_count, align32, align16);

    constexpr int64_t MAX_GRID_Y = 65535;

    if (plan.mode != Fp8RowDispatchMode::SCALAR_NW8) {
        // Zero static buffers: small per-call FP32 workspace only when Split-K is active.
        torch::Tensor partial_buf;
        float* partial_ptr = nullptr;
        if (plan.split_k > 1) {
            partial_buf = torch::empty(
                {plan.split_k, M, N}, x.options().dtype(torch::kFloat32));
            partial_ptr = partial_buf.data_ptr<float>();
        }

        int64_t m_off = 0;
        while (m_off < M) {
            const int64_t rem = M - m_off;
            const int64_t gy = std::min<int64_t>((rem + 7) >> 3, MAX_GRID_Y);
            switch (plan.mode) {
                case Fp8RowDispatchMode::TC256_NW2:
                    launch_fp8_row_tc256<2, false>(
                        xp, wp, sp, op, nullptr, static_cast<int>(M), static_cast<int>(m_off),
                        static_cast<int>(gy), static_cast<int>(N), static_cast<int>(K), 1, stream);
                    break;
                case Fp8RowDispatchMode::TC256_NW4:
                    launch_fp8_row_tc256<4, false>(
                        xp, wp, sp, op, nullptr, static_cast<int>(M), static_cast<int>(m_off),
                        static_cast<int>(gy), static_cast<int>(N), static_cast<int>(K), 1, stream);
                    break;
                case Fp8RowDispatchMode::TC256_NW8:
                    launch_fp8_row_tc256<8, false>(
                        xp, wp, sp, op, nullptr, static_cast<int>(M), static_cast<int>(m_off),
                        static_cast<int>(gy), static_cast<int>(N), static_cast<int>(K), 1, stream);
                    break;
                case Fp8RowDispatchMode::TC256_SPLITK_NW4:
                    launch_fp8_row_tc256<4, true>(
                        xp, wp, sp, op, partial_ptr, static_cast<int>(M), static_cast<int>(m_off),
                        static_cast<int>(gy), static_cast<int>(N), static_cast<int>(K), plan.split_k, stream);
                    break;
                case Fp8RowDispatchMode::TC256_SPLITK_NW8:
                    launch_fp8_row_tc256<8, true>(
                        xp, wp, sp, op, partial_ptr, static_cast<int>(M), static_cast<int>(m_off),
                        static_cast<int>(gy), static_cast<int>(N), static_cast<int>(K), plan.split_k, stream);
                    break;
                case Fp8RowDispatchMode::TC128_NW2:
                    launch_fp8_row_tc128<2>(
                        xp, wp, sp, op, static_cast<int>(M), static_cast<int>(m_off),
                        static_cast<int>(gy), static_cast<int>(N), static_cast<int>(K), stream);
                    break;
                case Fp8RowDispatchMode::TC128_NW4:
                    launch_fp8_row_tc128<4>(
                        xp, wp, sp, op, static_cast<int>(M), static_cast<int>(m_off),
                        static_cast<int>(gy), static_cast<int>(N), static_cast<int>(K), stream);
                    break;
                default:
                    break;
            }
            m_off += gy * 8;
        }

        if (plan.split_k > 1) {
            constexpr int RTHREADS = 128;
            const unsigned int rblocks_x = static_cast<unsigned int>((N + RTHREADS - 1) / RTHREADS);
            int64_t rm_off = 0;
            while (rm_off < M) {
                const int64_t rgy = std::min<int64_t>(M - rm_off, MAX_GRID_Y);
                dim3 rgrid(rblocks_x, static_cast<unsigned int>(rgy));
                fp8_row_splitk_reduce_kernel<<<rgrid, RTHREADS, 0, stream>>>(
                    partial_ptr, sp, op, static_cast<int>(M), static_cast<int>(rm_off),
                    static_cast<int>(N), plan.split_k);
                rm_off += rgy;
            }
        }
        return o;
    }

    // General scalar fallback for arbitrary K (K % 64 != 0 or <16B aligned)
    int64_t m_off = 0;
    while (m_off < M) {
        const int64_t rem = M - m_off;
        const bf16* x_cur = xp + static_cast<size_t>(m_off) * K;
        bf16* o_cur = op + static_cast<size_t>(m_off) * N;
        if (rem >= 4) {
            const int64_t chunks = std::min<int64_t>(rem / 4, MAX_GRID_Y);
            launch_fp8_scalar_chunk<4>(x_cur, wp, sp, o_cur, static_cast<int>(chunks),
                                       static_cast<int>(N), static_cast<int>(K), stream);
            m_off += chunks * 4;
        } else if (rem == 3) {
            launch_fp8_scalar_chunk<3>(x_cur, wp, sp, o_cur, 1,
                                       static_cast<int>(N), static_cast<int>(K), stream);
            m_off += 3;
        } else if (rem == 2) {
            launch_fp8_scalar_chunk<2>(x_cur, wp, sp, o_cur, 1,
                                       static_cast<int>(N), static_cast<int>(K), stream);
            m_off += 2;
        } else {
            launch_fp8_scalar_chunk<1>(x_cur, wp, sp, o_cur, 1,
                                       static_cast<int>(N), static_cast<int>(K), stream);
            m_off += 1;
        }
    }
    return o;
}

torch::Tensor fp8_lm_head_forward_cuda(
    torch::Tensor x, torch::Tensor w_fp8, torch::Tensor row_scales) {
    return fp8_row_linear_impl(x, w_fp8, row_scales, "fp8_lm_head_forward");
}

torch::Tensor fp8_row_linear_forward_cuda(
    torch::Tensor x, torch::Tensor w_fp8, torch::Tensor row_scales) {
    return fp8_row_linear_impl(x, w_fp8, row_scales, "fp8_row_linear_forward");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_int4_lm_head", &pack_int4_lm_head_cuda,
          "Pack BF16 [V, K] weight into symmetric group-128 INT4 (w_q [V, K/8] int32, scales [V, K/128] bf16)");
    m.def("int4_lm_head_forward", &int4_lm_head_forward_cuda,
          "Batch-invariant group-128 INT4 draft lm_head/linear forward (BM=1..8 single-pass, sm_120/sm_121, CUDA-graph safe)");
    m.def("int4_linear_forward", &int4_lm_head_forward_cuda,
          "Alias of int4_lm_head_forward for arbitrary [N, K] (K % 128 == 0) INT4 linear projections (BM=1..8 single-pass)");
    m.def("int4_shortlist_lm_head_forward", &int4_shortlist_lm_head_forward_cuda,
          "Batch-invariant group-128 INT4 shortlist draft lm_head forward with fused -1e4 tail fill (BM=1..8 single-pass, CUDA-graph safe)",
          py::arg("x"), py::arg("w_q_sub"), py::arg("scales_sub"),
          py::arg("full_V"), py::arg("fill_value") = -1e4);
    m.def("pack_fp8_lm_head", &pack_fp8_lm_head_cuda,
          "Pack BF16 [V, K] weight into per-row FP8 float8_e4m3fn (w_fp8 [V, K], scales [V] fp32)");
    m.def("fp8_lm_head_forward", &fp8_lm_head_forward_cuda,
          "Batch-invariant per-row FP8 Tensor-Core + Split-K lm_head/linear forward (BM=1..8 single-pass, sm_120/sm_121, CUDA-graph safe)");
    m.def("fp8_row_linear_forward", &fp8_row_linear_forward_cuda,
          "Batch-invariant per-row FP8-E4M3 Blackwell Tensor-Core + Split-K dense linear & lm_head forward (BM=1..8 single-pass, sm_120/sm_121, CUDA-graph safe)");
}
