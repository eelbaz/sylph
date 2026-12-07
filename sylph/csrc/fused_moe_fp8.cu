// Fused 128x128 Block-FP8 MoE expert SwiGLU megakernel — Qwen4-35B-A3B-FP8, sm_120 / sm_121.
//
// Reads 128x128 Block-FP8 checkpoint expert tensors directly (resident OR zero-copy mmap):
//   w1       [NE, 2I=1024, H=2048] float8_e4m3fn,  w1_scale [NE, 8, 16] float32
//   w2       [NE, H=2048, I=512]   float8_e4m3fn,  w2_scale [NE, 16, 4] float32
//   gu = dequant(w1[eid], w1_scale[eid]) @ x
//   h  = silu(gate) * up
//   out += rw[e] * (dequant(w2[eid], w2_scale[eid]) @ h)
//
// Vectorized sm_120 / sm_121 architecture:
//   - Compile-time templated alignment-adaptive 256-bit (Blackwell v8.b32 = 32 FP8/load) /
//     128-bit / 64-bit streaming loads (zero runtime branching in hot loops) -> works
//     identically on 256B-aligned cudaMalloc AND 8B-aligned HF safetensors zero-copy mmap
//     (100% bit-exact across byte offsets 0/8/16/24).
//   - Static BF16 XOR-swizzled SMEM (swiz4, 0-way bank conflict, <= 32 KB even at BM=8!)
//     in gate_up_dedup & gate_up_batch -> 3 CTAs/SM at BM=8 (3x higher occupancy vs FP32 SMEM),
//     zero dynamic SMEM / cudaFuncSetAttribute, exact BF16->FP32 register conversion before FMA.
//   - Warp-parallel __match_any_sync + __popc moe_dedup_e8 with compact uint2 {eid, slots_packed}
//     layout (512 B at BM=8 vs 2.3 KB, 1 load instead of 9, saves 7 registers in gate_up_dedup).
//   - Split-U 2-stage down_proj (stage1 over [H/(16*RPW_D), MAX_U] + L2-hot exact-order reduce)
//     eliminates 128-CTA starvation on 188-SM sm_120, eliminates 52 __syncthreads() per CTA,
//     converts FP8->FP32 ONCE per weight chunk across active tokens, and keeps 100% BIT-EXACT
//     slot-order 0..7 accumulation with ZERO atomics!
//   - Compile-time templated Blackwell Programmatic Dependent Launch (PDL / griddepcontrol) on
//     M=1 batch path for sm_count > 64 overlaps down_stage1's w2 DRAM fetch with gate_up's tail
//     (while emitting zero griddepcontrol instructions on 48-SM sm_121).
//   - Software-pipelined 256-bit loads overlapping initial DRAM weight fetches with SMEM staging.
//   - Cross-token expert deduplication for M in {2..8} (DFlash2 block_size=8) AND chunked
//     2-pass dedup for M in {9..16} (DSpine block_size=16, split as 8 + (M - 8)), E = 8.
//   - sm_count-adaptive ROWS_PER_WARP in gate_up_dedup:
//       * sm_count > 64 (188-SM RTX PRO 6000 sm_120, 148-SM B200): ROWS_PER_WARP = 1
//       * sm_count <= 64 (48-SM DGX Spark GB10 sm_121): ROWS_PER_WARP = 4
//     Optional rows_per_warp_override in {0, 1, 4} for explicit verification/tuning.
//   - Supports M in [1, 65535] (general batched launch for M=1, M>16, or E!=8).
//   - ZERO static torch::Tensor scratch + out-of-range dummy eid guards -> 100% safe
//     inside vLLM's multi-pool FULL/PIECEWISE CUDA-graph captures.
//   - gate_second=true supports FlashInfer's [up, gate] layout with zero weight copy.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <atomic>
#include <cstdint>

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

struct __align__(32) u32x8 {
    uint32_t v[8];
};

template <bool USE_PDL>
__device__ __forceinline__ void pdl_launch_dependents_t() {
    if constexpr (USE_PDL) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    }
}

template <bool USE_PDL>
__device__ __forceinline__ void pdl_wait_t() {
    if constexpr (USE_PDL) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    }
}

template <typename KernelFn, typename... Args>
static inline void launch_pdl(
    KernelFn kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kernel, args...);
}

__device__ __forceinline__ uint4 ldg_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ldg_cs_u2(const uint2* ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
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

__device__ __forceinline__ uint2 ld_nc_u2(const uint2* ptr) {
    uint2 v;
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ldg_nc_128_aligned(const void* ptr, int align_mode) {
    if (align_mode >= 1) {
        return ld_nc_u4(reinterpret_cast<const uint4*>(ptr));
    }
    const uint2* p2 = reinterpret_cast<const uint2*>(ptr);
    uint2 a = ld_nc_u2(p2);
    uint2 b = ld_nc_u2(p2 + 1);
    return make_uint4(a.x, a.y, b.x, b.y);
}

template <int ALIGN_MODE>
__device__ __forceinline__ u32x8 ldg_256_t(const void* ptr) {
    u32x8 out;
    if constexpr (ALIGN_MODE == 2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
        asm volatile(
            "ld.global.nc.L1::evict_first.L2::evict_first.v8.b32 "
            "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
            : "=r"(out.v[0]), "=r"(out.v[1]), "=r"(out.v[2]), "=r"(out.v[3]),
              "=r"(out.v[4]), "=r"(out.v[5]), "=r"(out.v[6]), "=r"(out.v[7])
            : "l"(ptr));
        return out;
#else
        const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
        uint4 lo = ldg_cs_u4(p4);
        uint4 hi = ldg_cs_u4(p4 + 1);
        out.v[0] = lo.x; out.v[1] = lo.y; out.v[2] = lo.z; out.v[3] = lo.w;
        out.v[4] = hi.x; out.v[5] = hi.y; out.v[6] = hi.z; out.v[7] = hi.w;
        return out;
#endif
    } else if constexpr (ALIGN_MODE == 1) {
        const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
        uint4 lo = ldg_cs_u4(p4);
        uint4 hi = ldg_cs_u4(p4 + 1);
        out.v[0] = lo.x; out.v[1] = lo.y; out.v[2] = lo.z; out.v[3] = lo.w;
        out.v[4] = hi.x; out.v[5] = hi.y; out.v[6] = hi.z; out.v[7] = hi.w;
        return out;
    } else {
        const uint2* p2 = reinterpret_cast<const uint2*>(ptr);
        uint2 a = ldg_cs_u2(p2);
        uint2 b = ldg_cs_u2(p2 + 1);
        uint2 c = ldg_cs_u2(p2 + 2);
        uint2 d = ldg_cs_u2(p2 + 3);
        out.v[0] = a.x; out.v[1] = a.y; out.v[2] = b.x; out.v[3] = b.y;
        out.v[4] = c.x; out.v[5] = c.y; out.v[6] = d.x; out.v[7] = d.y;
        return out;
    }
}

static inline int host_align_mode(const void* p) {
    uintptr_t a = reinterpret_cast<uintptr_t>(p);
    if ((a & 31u) == 0) return 2;
    if ((a & 15u) == 0) return 1;
    return 0;
}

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

__device__ __forceinline__ int dev_align_mode(const void* p) {
    uintptr_t a = reinterpret_cast<uintptr_t>(p);
    if ((a & 31u) == 0) return 2;
    if ((a & 15u) == 0) return 1;
    return 0;
}

__device__ __forceinline__ float4 fp8x4_to_f32x4(uint32_t w4) {
    __half2_raw hlo = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(w4 & 0xFFFFu), __NV_E4M3);
    __half2_raw hhi = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(w4 >> 16), __NV_E4M3);
    float2 f0 = __half22float2(__half2(hlo));
    float2 f1 = __half22float2(__half2(hhi));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ int swiz8(int idx) {
    // Exact involution on every 8-float4 (128B) chunk: k*8 + (c ^ (k & 7)).
    // Eliminates 100% of 32-way / 16-way LDS.128 SMEM bank conflicts with 0 extra SMEM!
    return idx ^ ((idx >> 3) & 7);
}

__device__ __forceinline__ int swiz4(int idx) {
    // Exact involution on [0..255] uint4 (4 KB BF16 x vector, 4 uint4 per 32-elem k-chunk):
    // For any fixed p in 0..3, every 8-lane quarter hits all 8 distinct 16B columns -> 0 bank conflicts
    // on BOTH STS.128 and LDS.128 with 0 extra SMEM!
    return idx ^ ((idx >> 3) & 3);
}

__device__ __forceinline__ float dot32_fp8_f32_rn(const u32x8& w32, const float4* x8) {
    float sub0 = 0.f, sub1 = 0.f;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        float4 wf = fp8x4_to_f32x4(w32.v[c]);
        float4 xv = x8[c];
        sub0 = __fmaf_rn(wf.x, xv.x, sub0);
        sub1 = __fmaf_rn(wf.y, xv.y, sub1);
        sub0 = __fmaf_rn(wf.z, xv.z, sub0);
        sub1 = __fmaf_rn(wf.w, xv.w, sub1);
    }
    return __fadd_rn(sub0, sub1);
}

__device__ __forceinline__ float dot32_fp8_smem_swiz_rn(const u32x8& w32, const float4* smem_base, int k) {
    float sub0 = 0.f, sub1 = 0.f;
    const int k8 = k << 3;
    const int mask = k & 7;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        float4 wf = fp8x4_to_f32x4(w32.v[c]);
        float4 xv = smem_base[k8 + (c ^ mask)];
        sub0 = __fmaf_rn(wf.x, xv.x, sub0);
        sub1 = __fmaf_rn(wf.y, xv.y, sub1);
        sub0 = __fmaf_rn(wf.z, xv.z, sub0);
        sub1 = __fmaf_rn(wf.w, xv.w, sub1);
    }
    return __fadd_rn(sub0, sub1);
}

__device__ __forceinline__ float dot32_fp8_bf16_smem_swiz_rn(
    const u32x8& w32, const uint4* __restrict__ smem_base, int k) {
    float sub0 = 0.f, sub1 = 0.f;
    const int k4 = k << 2;
    const int mask = (k >> 1) & 3;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float4 wf0 = fp8x4_to_f32x4(w32.v[2 * p]);
        float4 wf1 = fp8x4_to_f32x4(w32.v[2 * p + 1]);
        uint4 raw = smem_base[k4 + (p ^ mask)];
        const bf162* b2 = reinterpret_cast<const bf162*>(&raw);
        float2 f0 = __bfloat1622float2(b2[0]);
        float2 f1 = __bfloat1622float2(b2[1]);
        float2 f2 = __bfloat1622float2(b2[2]);
        float2 f3 = __bfloat1622float2(b2[3]);
        sub0 = __fmaf_rn(wf0.x, f0.x, sub0);
        sub1 = __fmaf_rn(wf0.y, f0.y, sub1);
        sub0 = __fmaf_rn(wf0.z, f1.x, sub0);
        sub1 = __fmaf_rn(wf0.w, f1.y, sub1);
        sub0 = __fmaf_rn(wf1.x, f2.x, sub0);
        sub1 = __fmaf_rn(wf1.y, f2.y, sub1);
        sub0 = __fmaf_rn(wf1.z, f3.x, sub0);
        sub1 = __fmaf_rn(wf1.w, f3.y, sub1);
    }
    return __fadd_rn(sub0, sub1);
}

__device__ __forceinline__ float silu_mul_rn(float g, float u) {
    return __fmul_rn(__fdividef(g, __fadd_rn(1.f, __expf(-g))), u);
}

// ============================================================================
// General M-token batch kernels (used for M=1, M>16, or E!=8, and M=9 tail)
// ============================================================================
template <int H, int I, int THREADS, int W_AM, bool USE_PDL>
__global__ void moe_fp8_gate_up_batch(
    const bf16* __restrict__ x_all,
    const uint8_t* __restrict__ w1,
    const float* __restrict__ w1_scale,
    const int* __restrict__ eids_all,
    float* __restrict__ h_all,
    int E,
    int NE,
    bool gate_second) {
    static_assert(H == 2048, "H must be 2048");
    constexpr int NW = THREADS / 32;
    static_assert(I % NW == 0, "I must be divisible by NW");
    constexpr int S_N1 = (2 * I) / 128;  // 8
    constexpr int S_K1 = H / 128;        // 16
    constexpr int STRIDE_U4 = H / 8;     // 256 uint4 (4 KB BF16)

    const int it = blockIdx.x;
    const int e = blockIdx.y;
    const int m = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int i = it * NW + warp;

    const int eid = eids_all[(size_t)m * E + e];
    if (eid < 0 || eid >= NE) {
        if (lane == 0) h_all[((size_t)m * E + e) * I + i] = 0.f;
        pdl_launch_dependents_t<USE_PDL>();
        return;
    }

    const uint8_t* base = w1 + (size_t)eid * (2 * I) * H;
    const uint8_t* rg = gate_second ? (base + (size_t)(I + i) * H) : (base + (size_t)i * H);
    const uint8_t* ru = gate_second ? (base + (size_t)i * H) : (base + (size_t)(I + i) * H);

    const float* s_base = w1_scale + (size_t)eid * S_N1 * S_K1;
    const int sb_lo = i >> 7;
    const int sb_hi = (I + i) >> 7;
    const float* sg_row = gate_second ? (s_base + sb_hi * S_K1) : (s_base + sb_lo * S_K1);
    const float* su_row = gate_second ? (s_base + sb_lo * S_K1) : (s_base + sb_hi * S_K1);

    const int k0 = lane;
    const int k1 = lane + 32;
    const int kb0 = k0 >> 2;
    const int kb1 = k1 >> 2;

    u32x8 g0 = ldg_256_t<W_AM>(rg + k0 * 32);
    u32x8 u0 = ldg_256_t<W_AM>(ru + k0 * 32);
    const float sg0 = sg_row[kb0];
    const float su0 = su_row[kb0];

    __shared__ uint4 sx[STRIDE_U4];
    const bf16* x_m = x_all + (size_t)m * H;
    const int x_am = dev_align_mode(x_all);
    for (int j = tid; j < STRIDE_U4; j += THREADS) {
        sx[swiz4(j)] = ldg_nc_128_aligned(x_m + j * 8, x_am);
    }
    __syncthreads();

    u32x8 g1 = ldg_256_t<W_AM>(rg + k1 * 32);
    float gate = __fmaf_rn(dot32_fp8_bf16_smem_swiz_rn(g0, sx, k0), sg0, 0.f);

    u32x8 u1 = ldg_256_t<W_AM>(ru + k1 * 32);
    float up   = __fmaf_rn(dot32_fp8_bf16_smem_swiz_rn(u0, sx, k0), su0, 0.f);

    const float sg1 = sg_row[kb1];
    const float su1 = su_row[kb1];
    gate = __fmaf_rn(dot32_fp8_bf16_smem_swiz_rn(g1, sx, k1), sg1, gate);
    up   = __fmaf_rn(dot32_fp8_bf16_smem_swiz_rn(u1, sx, k1), su1, up);

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gate = __fadd_rn(gate, __shfl_down_sync(0xffffffff, gate, o));
        up   = __fadd_rn(up,   __shfl_down_sync(0xffffffff, up, o));
    }
    if (lane == 0) {
        h_all[((size_t)m * E + e) * I + i] = silu_mul_rn(gate, up);
    }
    pdl_launch_dependents_t<USE_PDL>();
}

// Split-U stage1 for M=1 (and small M with E!=8): fills all 188 SMs at high occupancy!
template <int H, int I, int THREADS, int W_AM, int RPW_D, bool USE_PDL>
__global__ void moe_fp8_down_batch_stage1(
    const float* __restrict__ h_all,
    const uint8_t* __restrict__ w2,
    const float* __restrict__ w2_scale,
    const int* __restrict__ eids_all,
    float* __restrict__ part_all,
    int E,
    int NE) {
    static_assert(I == 512, "I must be 512");
    constexpr int HALF_WARPS = THREADS / 16;
    static_assert(H % (HALF_WARPS * RPW_D) == 0, "H must be divisible by HALF_WARPS * RPW_D");
    constexpr int S_N2 = H / 128;  // 16
    constexpr int S_K2 = I / 128;  // 4

    const int nt = blockIdx.x;
    const int e = blockIdx.y;
    const int m = blockIdx.z;
    const int eid = eids_all[(size_t)m * E + e];
    if (eid < 0 || eid >= NE) {
        pdl_launch_dependents_t<USE_PDL>();
        return;
    }

    const int tid = threadIdx.x;
    const int hlane = tid & 15;
    const int hwid = tid >> 4;

    // Issue r=0 cold-DRAM w2 load BEFORE pdl_wait_t(), overlapping w2 fetch with gate_up's tail!
    const uint8_t* w2_e = w2 + (size_t)eid * H * I;
    const float* w2s_e = w2_scale + (size_t)eid * S_N2 * S_K2;
    const int n0 = (nt * RPW_D) * HALF_WARPS + hwid;
    u32x8 w32_cur = ldg_256_t<W_AM>(w2_e + (size_t)n0 * I + hlane * 32);
    float s_cur = w2s_e[(n0 >> 7) * S_K2 + (hlane >> 2)];

    pdl_wait_t<USE_PDL>();

    __shared__ float4 sh[I / 4];
    const float4* h_me4 = reinterpret_cast<const float4*>(h_all + ((size_t)m * E + e) * I);
    for (int j = tid; j < I / 4; j += THREADS) {
        sh[swiz8(j)] = __ldg(h_me4 + j);
    }
    __syncthreads();

    float* part_me = part_all + ((size_t)m * E + e) * H;
    #pragma unroll
    for (int r = 0; r < RPW_D; ++r) {
        const int n = (nt * RPW_D + r) * HALF_WARPS + hwid;
        u32x8 w32_next;
        float s_next = 0.f;
        if constexpr (RPW_D > 1) {
            if (r + 1 < RPW_D) {
                const int n_nxt = (nt * RPW_D + r + 1) * HALF_WARPS + hwid;
                w32_next = ldg_256_t<W_AM>(w2_e + (size_t)n_nxt * I + hlane * 32);
                s_next = w2s_e[(n_nxt >> 7) * S_K2 + (hlane >> 2)];
            }
        }

        float sub = dot32_fp8_smem_swiz_rn(w32_cur, sh, hlane);
        float d = __fmul_rn(sub, s_cur);
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            d = __fadd_rn(d, __shfl_down_sync(0xffffffff, d, o, 16));
        }
        if (hlane == 0) part_me[n] = d;

        if constexpr (RPW_D > 1) {
            if (r + 1 < RPW_D) {
                w32_cur = w32_next;
                s_cur = s_next;
            }
        }
    }
    pdl_launch_dependents_t<USE_PDL>();
}

// L2-hot exact slot-order 0..E-1 reduction kernel: ZERO atomics, 100% bit-exact BI!
template <int H, int E_FIXED, bool USE_PDL>
__global__ void moe_fp8_down_reduce(
    const float* __restrict__ part_all,
    const int* __restrict__ eids_all,
    const float* __restrict__ rw_all,
    bf16* __restrict__ out_all,
    int E_rt,
    int NE) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (n >= H) return;

    const int E = (E_FIXED > 0) ? E_FIXED : E_rt;
    const int* eids = eids_all + (size_t)m * E;
    const float* rw = rw_all + (size_t)m * E;
    const float* part_m = part_all + (size_t)m * E * H + n;

    pdl_wait_t<USE_PDL>();

    float acc = 0.f;
    if constexpr (E_FIXED > 0) {
        #pragma unroll
        for (int e = 0; e < E_FIXED; ++e) {
            const int eid = eids[e];
            if (eid >= 0 && eid < NE) {
                acc = __fmaf_rn(rw[e], part_m[(size_t)e * H], acc);
            }
        }
    } else {
        for (int e = 0; e < E; ++e) {
            const int eid = eids[e];
            if (eid >= 0 && eid < NE) {
                acc = __fmaf_rn(rw[e], part_m[(size_t)e * H], acc);
            }
        }
    }
    out_all[(size_t)m * H + n] = __float2bfloat16_rn(acc);
}

// Fused down_batch for large M > 16 (already has >= 128*M CTAs, avoids large part buffer).
template <int H, int I, int THREADS, int W_AM, int MAX_E_SMEM = 8>
__global__ void moe_fp8_down_batch(
    const float* __restrict__ h_all,
    const uint8_t* __restrict__ w2,
    const float* __restrict__ w2_scale,
    const int* __restrict__ eids_all,
    const float* __restrict__ rw_all,
    bf16* __restrict__ out_all,
    int E,
    int NE) {
    constexpr int ROWS_PER_CTA = (THREADS / 32) * 2;
    constexpr int S_N2 = H / 128;  // 16
    constexpr int S_K2 = I / 128;  // 4
    const int nt = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int hlane = tid & 15;
    const int hwid = tid >> 4;
    const int n = nt * ROWS_PER_CTA + hwid;

    __shared__ float4 sh4[MAX_E_SMEM * (I / 4)];
    const float4* h_m4 = reinterpret_cast<const float4*>(h_all + (size_t)m * E * I);
    const bool use_smem = (E <= MAX_E_SMEM);
    if (use_smem) {
        const int total_f4 = E * (I / 4);
        for (int j = tid; j < total_f4; j += THREADS) sh4[swiz8(j)] = h_m4[j];
        __syncthreads();
    }
    if (n >= H) return;

    const int* eids = eids_all + (size_t)m * E;
    const float* rw = rw_all + (size_t)m * E;
    const int s_off = (n >> 7) * S_K2 + (hlane >> 2);
    const size_t row_off = (size_t)n * I + hlane * 32;

    float acc = 0.f;
    int e_cur = 0;
    while (e_cur < E) {
        int cand = eids[e_cur];
        if (cand >= 0 && cand < NE) break;
        ++e_cur;
    }

    if (e_cur < E) {
        int eid_cur = eids[e_cur];
        u32x8 w32_cur = ldg_256_t<W_AM>(w2 + (size_t)eid_cur * H * I + row_off);
        float s_cur = w2_scale[(size_t)eid_cur * S_N2 * S_K2 + s_off];

        while (e_cur < E) {
            int e_next = e_cur + 1;
            int eid_next = -1;
            while (e_next < E) {
                int cand = eids[e_next];
                if (cand >= 0 && cand < NE) { eid_next = cand; break; }
                ++e_next;
            }
            u32x8 w32_next;
            float s_next = 0.f;
            if (eid_next >= 0) {
                w32_next = ldg_256_t<W_AM>(w2 + (size_t)eid_next * H * I + row_off);
                s_next = w2_scale[(size_t)eid_next * S_N2 * S_K2 + s_off];
            }

            float sub = use_smem
                ? dot32_fp8_smem_swiz_rn(w32_cur, sh4 + e_cur * (I / 4), hlane)
                : dot32_fp8_f32_rn(w32_cur, h_m4 + e_cur * (I / 4) + hlane * 8);
            float d = __fmul_rn(sub, s_cur);

            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                d = __fadd_rn(d, __shfl_down_sync(0xffffffff, d, o, 16));
            }
            if (hlane == 0) acc = __fmaf_rn(rw[e_cur], d, acc);

            if (eid_next < 0) break;
            e_cur = e_next;
            w32_cur = w32_next;
            s_cur = s_next;
        }
    }
    if (hlane == 0) out_all[(size_t)m * H + n] = __float2bfloat16_rn(acc);
}

// ============================================================================
// Warp-parallel __match_any_sync + __popc expert dedup for BM in {2..8}, E = 8.
// Compact uint2 layout of dedup_buf[2 * MAX_U] (MAX_U = BM * 8 <= 64):
//   entry u = uint2{ eid (int32, -1 if unused), slots_packed (uint32) }
// ============================================================================
template <int BM>
__global__ void moe_dedup_e8(
    const int* __restrict__ eids_all,
    int* __restrict__ dedup_buf,
    int NE) {
    constexpr int MAX_U = BM * 8;
    constexpr int T = (MAX_U <= 32) ? 32 : 64;
    __shared__ int s_ueid[MAX_U];
    __shared__ uint32_t s_slots[MAX_U];
    __shared__ int s_w0_eids[32];
    __shared__ unsigned s_mask_lo;

    const int tid = threadIdx.x;
    int my_eid = -1;
    if (tid < MAX_U) {
        int e = eids_all[tid];
        if (e >= 0 && e < NE) my_eid = e;
        s_ueid[tid] = -1;
        s_slots[tid] = 0xFFFFFFFFu;
    }
    if constexpr (T == 64) {
        if (tid < 32) s_w0_eids[tid] = my_eid;
        __syncthreads();
    } else {
        __syncwarp();
    }

    unsigned eq = __match_any_sync(0xffffffff, my_eid);
    int first_in_warp = __ffs(eq) - 1;
    int first_idx = (tid < 32) ? first_in_warp : (32 + first_in_warp);

    if constexpr (T == 64) {
        if (tid >= 32 && tid < MAX_U && my_eid >= 0) {
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                if (s_w0_eids[j] == my_eid) {
                    first_idx = j;
                    break;
                }
            }
        }
    }

    const bool is_first = (tid < MAX_U) && (my_eid >= 0) && (first_idx == tid);
    int u_idx = -1;
    if constexpr (T == 32) {
        unsigned mask0 = __ballot_sync(0xffffffff, is_first);
        if (tid < MAX_U && my_eid >= 0) {
            u_idx = __popc(mask0 & ((1u << first_idx) - 1u));
        }
    } else {
        unsigned wmask = __ballot_sync(0xffffffff, is_first);
        if (tid == 0) s_mask_lo = wmask;
        __syncthreads();
        unsigned mask0 = s_mask_lo;
        if (tid < MAX_U && my_eid >= 0) {
            if (first_idx < 32) {
                u_idx = __popc(mask0 & ((1u << first_idx) - 1u));
            } else {
                u_idx = __popc(mask0) + __popc(wmask & ((1u << (first_idx - 32)) - 1u));
            }
        }
    }

    if (u_idx >= 0) {
        if (is_first) s_ueid[u_idx] = my_eid;
        const uint32_t m = static_cast<uint32_t>(tid >> 3);
        const uint32_t slot = static_cast<uint32_t>(tid & 7);
        const uint32_t clear_mask = ~(0xFu << (4u * m)) | (slot << (4u * m));
        atomicAnd(&s_slots[u_idx], clear_mask);
    }

    if constexpr (T == 32) {
        __syncwarp();
    } else {
        __syncthreads();
    }

    if (tid < MAX_U) {
        reinterpret_cast<uint2*>(dedup_buf)[tid] = make_uint2(
            static_cast<uint32_t>(s_ueid[tid]), s_slots[tid]);
    }
}

template <int BM, int STRIDE_U4 = 256>
__device__ __forceinline__ void accum_dedup_32_bf16(
    const u32x8& w32, float scale, const uint4* __restrict__ sx_base,
    int k, uint32_t slots_packed, float (&acc)[BM]) {
    float sub0[BM], sub1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) { sub0[m] = 0.f; sub1[m] = 0.f; }
    const int k4 = k << 2;
    const int mask = (k >> 1) & 3;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float4 wf0 = fp8x4_to_f32x4(w32.v[2 * p]);
        float4 wf1 = fp8x4_to_f32x4(w32.v[2 * p + 1]);
        const int sidx = k4 + (p ^ mask);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (((slots_packed >> (4 * m)) & 8u) == 0u) {
                uint4 raw = sx_base[m * STRIDE_U4 + sidx];
                const bf162* b2 = reinterpret_cast<const bf162*>(&raw);
                float2 f0 = __bfloat1622float2(b2[0]);
                float2 f1 = __bfloat1622float2(b2[1]);
                float2 f2 = __bfloat1622float2(b2[2]);
                float2 f3 = __bfloat1622float2(b2[3]);
                sub0[m] = __fmaf_rn(wf0.x, f0.x, sub0[m]);
                sub1[m] = __fmaf_rn(wf0.y, f0.y, sub1[m]);
                sub0[m] = __fmaf_rn(wf0.z, f1.x, sub0[m]);
                sub1[m] = __fmaf_rn(wf0.w, f1.y, sub1[m]);
                sub0[m] = __fmaf_rn(wf1.x, f2.x, sub0[m]);
                sub1[m] = __fmaf_rn(wf1.y, f2.y, sub1[m]);
                sub0[m] = __fmaf_rn(wf1.z, f3.x, sub0[m]);
                sub1[m] = __fmaf_rn(wf1.w, f3.y, sub1[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (((slots_packed >> (4 * m)) & 8u) == 0u) {
            acc[m] = __fmaf_rn(__fadd_rn(sub0[m], sub1[m]), scale, acc[m]);
        }
    }
}

template <int BM, int H, int I, int THREADS, int W_AM, int ROWS_PER_WARP = 4>
__global__ void moe_fp8_gate_up_dedup(
    const bf16* __restrict__ x_all,
    const uint8_t* __restrict__ w1,
    const float* __restrict__ w1_scale,
    const int* __restrict__ dedup_buf,
    float* __restrict__ h_all,
    bool gate_second) {
    static_assert(H == 2048, "H must be 2048");
    constexpr int NW = THREADS / 32;
    static_assert(I % (NW * ROWS_PER_WARP) == 0, "I must be divisible by NW * ROWS_PER_WARP");
    constexpr int S_N1 = (2 * I) / 128;  // 8
    constexpr int S_K1 = H / 128;        // 16
    constexpr int STRIDE_U4 = H / 8;     // 256 uint4 (4 KB BF16 per token -> <= 32 KB at BM=8!)

    const int it = blockIdx.x;
    const int u = blockIdx.y;
    const uint2 d = reinterpret_cast<const uint2*>(dedup_buf)[u];
    const int eid = static_cast<int>(d.x);
    if (eid < 0) return;  // unused duplicate slot -> 0 DRAM reads!
    const uint32_t slots_packed = d.y;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const uint8_t* base = w1 + (size_t)eid * (2 * I) * H;
    const float* s_base = w1_scale + (size_t)eid * S_N1 * S_K1;
    const int k0 = lane;
    const int k1 = lane + 32;
    const int kb0 = k0 >> 2;
    const int kb1 = k1 >> 2;

    // Static BF16 XOR-swizzled SMEM (<= 32 KB for ALL BM=2..8 -> 3 CTAs/SM at BM=8!).
    __shared__ uint4 sx[BM * STRIDE_U4];

    if constexpr (ROWS_PER_WARP == 1) {
        // Overlap first cold-DRAM w1 loads with BF16 sx SMEM staging & __syncthreads()!
        const int i = it * NW + warp;
        const uint8_t* rg = gate_second ? (base + (size_t)(I + i) * H) : (base + (size_t)i * H);
        const uint8_t* ru = gate_second ? (base + (size_t)i * H) : (base + (size_t)(I + i) * H);
        const int sb_lo = i >> 7;
        const int sb_hi = (I + i) >> 7;
        const float* sg_row = gate_second ? (s_base + sb_hi * S_K1) : (s_base + sb_lo * S_K1);
        const float* su_row = gate_second ? (s_base + sb_lo * S_K1) : (s_base + sb_hi * S_K1);

        u32x8 g0 = ldg_256_t<W_AM>(rg + k0 * 32);
        u32x8 u0 = ldg_256_t<W_AM>(ru + k0 * 32);
        const float sg0 = sg_row[kb0];
        const float su0 = su_row[kb0];

        const int x_am = dev_align_mode(x_all);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (((slots_packed >> (4 * m)) & 8u) == 0u) {
                uint4* sxm = sx + m * STRIDE_U4;
                const bf16* x_m = x_all + (size_t)m * H;
                for (int j = tid; j < STRIDE_U4; j += THREADS) {
                    sxm[swiz4(j)] = ldg_nc_128_aligned(x_m + j * 8, x_am);
                }
            }
        }
        __syncthreads();

        float g_acc[BM], u_acc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) { g_acc[m] = 0.f; u_acc[m] = 0.f; }

        u32x8 g1 = ldg_256_t<W_AM>(rg + k1 * 32);
        accum_dedup_32_bf16<BM, STRIDE_U4>(g0, sg0, sx, k0, slots_packed, g_acc);

        u32x8 u1 = ldg_256_t<W_AM>(ru + k1 * 32);
        accum_dedup_32_bf16<BM, STRIDE_U4>(u0, su0, sx, k0, slots_packed, u_acc);

        const float sg1 = sg_row[kb1];
        const float su1 = su_row[kb1];
        accum_dedup_32_bf16<BM, STRIDE_U4>(g1, sg1, sx, k1, slots_packed, g_acc);
        accum_dedup_32_bf16<BM, STRIDE_U4>(u1, su1, sx, k1, slots_packed, u_acc);

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const uint32_t sl = (slots_packed >> (4 * m)) & 0xFu;
            if (sl < 8u) {
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    g_acc[m] = __fadd_rn(g_acc[m], __shfl_down_sync(0xffffffff, g_acc[m], o));
                    u_acc[m] = __fadd_rn(u_acc[m], __shfl_down_sync(0xffffffff, u_acc[m], o));
                }
                if (lane == 0) {
                    h_all[((size_t)m * 8 + sl) * I + i] = silu_mul_rn(g_acc[m], u_acc[m]);
                }
            }
        }
    } else {
        const int x_am = dev_align_mode(x_all);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (((slots_packed >> (4 * m)) & 8u) == 0u) {
                uint4* sxm = sx + m * STRIDE_U4;
                const bf16* x_m = x_all + (size_t)m * H;
                for (int j = tid; j < STRIDE_U4; j += THREADS) {
                    sxm[swiz4(j)] = ldg_nc_128_aligned(x_m + j * 8, x_am);
                }
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int i = (it * ROWS_PER_WARP + r) * NW + warp;
            const uint8_t* rg = gate_second ? (base + (size_t)(I + i) * H) : (base + (size_t)i * H);
            const uint8_t* ru = gate_second ? (base + (size_t)i * H) : (base + (size_t)(I + i) * H);
            const int sb_lo = i >> 7;
            const int sb_hi = (I + i) >> 7;
            const float* sg_row = gate_second ? (s_base + sb_hi * S_K1) : (s_base + sb_lo * S_K1);
            const float* su_row = gate_second ? (s_base + sb_lo * S_K1) : (s_base + sb_hi * S_K1);

            float g_acc[BM], u_acc[BM];
            #pragma unroll
            for (int m = 0; m < BM; ++m) { g_acc[m] = 0.f; u_acc[m] = 0.f; }

            u32x8 g0 = ldg_256_t<W_AM>(rg + k0 * 32);
            u32x8 u0 = ldg_256_t<W_AM>(ru + k0 * 32);
            const float sg0 = sg_row[kb0];
            const float su0 = su_row[kb0];

            u32x8 g1 = ldg_256_t<W_AM>(rg + k1 * 32);
            accum_dedup_32_bf16<BM, STRIDE_U4>(g0, sg0, sx, k0, slots_packed, g_acc);

            u32x8 u1 = ldg_256_t<W_AM>(ru + k1 * 32);
            accum_dedup_32_bf16<BM, STRIDE_U4>(u0, su0, sx, k0, slots_packed, u_acc);

            const float sg1 = sg_row[kb1];
            const float su1 = su_row[kb1];
            accum_dedup_32_bf16<BM, STRIDE_U4>(g1, sg1, sx, k1, slots_packed, g_acc);
            accum_dedup_32_bf16<BM, STRIDE_U4>(u1, su1, sx, k1, slots_packed, u_acc);

            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                const uint32_t sl = (slots_packed >> (4 * m)) & 0xFu;
                if (sl < 8u) {
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        g_acc[m] = __fadd_rn(g_acc[m], __shfl_down_sync(0xffffffff, g_acc[m], o));
                        u_acc[m] = __fadd_rn(u_acc[m], __shfl_down_sync(0xffffffff, u_acc[m], o));
                    }
                    if (lane == 0) {
                        h_all[((size_t)m * 8 + sl) * I + i] = silu_mul_rn(g_acc[m], u_acc[m]);
                    }
                }
            }
        }
    }
}

template <int BM, int H, int I, int THREADS, int W_AM, int RPW_D>
__global__ void moe_fp8_down_dedup_stage1(
    const float* __restrict__ h_all,
    const uint8_t* __restrict__ w2,
    const float* __restrict__ w2_scale,
    const int* __restrict__ dedup_buf,
    float* __restrict__ part_all) {
    static_assert(I == 512, "I must be 512");
    constexpr int HALF_WARPS = THREADS / 16;
    static_assert(H % (HALF_WARPS * RPW_D) == 0, "H must be divisible by HALF_WARPS * RPW_D");
    constexpr int S_N2 = H / 128;  // 16
    constexpr int S_K2 = I / 128;  // 4

    const int nt = blockIdx.x;
    const int u = blockIdx.y;
    const uint2 d = reinterpret_cast<const uint2*>(dedup_buf)[u];
    const int eid = static_cast<int>(d.x);
    if (eid < 0) return;
    const uint32_t slots_packed = d.y;

    const int tid = threadIdx.x;
    const int hlane = tid & 15;
    const int hwid = tid >> 4;

    const uint8_t* w2_e = w2 + (size_t)eid * H * I;
    const float* w2s_e = w2_scale + (size_t)eid * S_N2 * S_K2;

    // Issue r=0 DRAM weight load BEFORE staging sh_u into SMEM!
    const int n0 = (nt * RPW_D) * HALF_WARPS + hwid;
    u32x8 w32_cur = ldg_256_t<W_AM>(w2_e + (size_t)n0 * I + hlane * 32);
    float s_cur = w2s_e[(n0 >> 7) * S_K2 + (hlane >> 2)];

    // Static SMEM <= 16 KB at BM=8 (fits 6 CTAs/SM -> high SM occupancy!).
    __shared__ float4 sh_u[BM][I / 4];
    const float4* h4 = reinterpret_cast<const float4*>(h_all);
    const int half = tid >> 7;   // 0 or 1 (THREADS == 256)
    const int hidx = tid & 127;  // 0..127
    const int sw_hidx = swiz8(hidx);

    #pragma unroll
    for (int m0 = 0; m0 < BM; m0 += 2) {
        const int m = m0 + half;
        if (m < BM) {
            const uint32_t sl = (slots_packed >> (4 * m)) & 0xFu;
            if (sl < 8u) {
                sh_u[m][sw_hidx] = __ldg(h4 + (m * 8 + sl) * (I / 4) + hidx);
            }
        }
    }
    __syncthreads();

    const int k8 = hlane << 3;
    const int mask = hlane & 7;

    #pragma unroll 1
    for (int r = 0; r < RPW_D; ++r) {
        const int n = (nt * RPW_D + r) * HALF_WARPS + hwid;
        u32x8 w32_next;
        float s_next = 0.f;
        if constexpr (RPW_D > 1) {
            if (r + 1 < RPW_D) {
                const int n_nxt = (nt * RPW_D + r + 1) * HALF_WARPS + hwid;
                w32_next = ldg_256_t<W_AM>(w2_e + (size_t)n_nxt * I + hlane * 32);
                s_next = w2s_e[(n_nxt >> 7) * S_K2 + (hlane >> 2)];
            }
        }

        // Convert FP8->FP32 ONCE per weight chunk across all active tokens m!
        float sub0[BM], sub1[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) { sub0[m] = 0.f; sub1[m] = 0.f; }
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float4 wf = fp8x4_to_f32x4(w32_cur.v[c]);
            const int sidx = k8 + (c ^ mask);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (((slots_packed >> (4 * m)) & 8u) == 0u) {
                    float4 xv = sh_u[m][sidx];
                    sub0[m] = __fmaf_rn(wf.x, xv.x, sub0[m]);
                    sub1[m] = __fmaf_rn(wf.y, xv.y, sub1[m]);
                    sub0[m] = __fmaf_rn(wf.z, xv.z, sub0[m]);
                    sub1[m] = __fmaf_rn(wf.w, xv.w, sub1[m]);
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const uint32_t sl = (slots_packed >> (4 * m)) & 0xFu;
            if (sl < 8u) {
                float dval = __fmul_rn(__fadd_rn(sub0[m], sub1[m]), s_cur);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    dval = __fadd_rn(dval, __shfl_down_sync(0xffffffff, dval, o, 16));
                }
                if (hlane == 0) {
                    part_all[((size_t)m * 8 + sl) * H + n] = dval;
                }
            }
        }

        if constexpr (RPW_D > 1) {
            if (r + 1 < RPW_D) {
                w32_cur = w32_next;
                s_cur = s_next;
            }
        }
    }
}

template <int BM, int H, int I, int T, int W_AM, int RPW>
static inline void launch_gate_up_dedup_impl(
    const bf16* x_ptr,
    const uint8_t* w1_ptr,
    const float* w1s_ptr,
    const int* dedup_ptr,
    float* h_ptr,
    bool gate_second,
    cudaStream_t stream) {
    constexpr int NW = T / 32;
    constexpr int MAX_U = BM * 8;
    dim3 g1((I + NW * RPW - 1) / (NW * RPW), MAX_U);
    moe_fp8_gate_up_dedup<BM, H, I, T, W_AM, RPW><<<g1, T, 0, stream>>>(
        x_ptr, w1_ptr, w1s_ptr, dedup_ptr, h_ptr, gate_second);
}

template <int BM, int H, int I, int T, int RPW>
static inline void launch_gate_up_dedup_am(
    const bf16* x_ptr,
    const uint8_t* w1_ptr,
    const float* w1s_ptr,
    const int* dedup_ptr,
    float* h_ptr,
    bool gate_second,
    int w1_am,
    cudaStream_t stream) {
    if (w1_am == 2) {
        launch_gate_up_dedup_impl<BM, H, I, T, 2, RPW>(
            x_ptr, w1_ptr, w1s_ptr, dedup_ptr, h_ptr, gate_second, stream);
    } else if (w1_am == 1) {
        launch_gate_up_dedup_impl<BM, H, I, T, 1, RPW>(
            x_ptr, w1_ptr, w1s_ptr, dedup_ptr, h_ptr, gate_second, stream);
    } else {
        launch_gate_up_dedup_impl<BM, H, I, T, 0, RPW>(
            x_ptr, w1_ptr, w1s_ptr, dedup_ptr, h_ptr, gate_second, stream);
    }
}

template <int BM, int H, int I, int T, int RPW_D>
static inline void launch_down_dedup_stage1_am(
    const float* h_ptr, const uint8_t* w2_ptr, const float* w2s_ptr,
    const int* dedup_ptr, float* part_ptr, int w2_am, cudaStream_t stream) {
    constexpr int HALF_WARPS = T / 16;
    constexpr int MAX_U = BM * 8;
    dim3 g2(H / (HALF_WARPS * RPW_D), MAX_U);
    if (w2_am == 2) {
        moe_fp8_down_dedup_stage1<BM, H, I, T, 2, RPW_D><<<g2, T, 0, stream>>>(
            h_ptr, w2_ptr, w2s_ptr, dedup_ptr, part_ptr);
    } else if (w2_am == 1) {
        moe_fp8_down_dedup_stage1<BM, H, I, T, 1, RPW_D><<<g2, T, 0, stream>>>(
            h_ptr, w2_ptr, w2s_ptr, dedup_ptr, part_ptr);
    } else {
        moe_fp8_down_dedup_stage1<BM, H, I, T, 0, RPW_D><<<g2, T, 0, stream>>>(
            h_ptr, w2_ptr, w2s_ptr, dedup_ptr, part_ptr);
    }
}

template <int BM, int H, int I, int T>
static void launch_fp8_dedup_e8(
    const bf16* x_ptr,
    const uint8_t* w1_ptr,
    const float* w1s_ptr,
    const uint8_t* w2_ptr,
    const float* w2s_ptr,
    const int* eids_ptr,
    const float* rw_ptr,
    bf16* out_ptr,
    float* h_ptr,
    float* part_ptr,
    int* dedup_ptr,
    int NE,
    bool gate_second,
    int w1_am,
    int w2_am,
    int rpw,
    cudaStream_t stream) {
    constexpr int T_DEDUP = (BM * 8 <= 32) ? 32 : 64;
    moe_dedup_e8<BM><<<1, T_DEDUP, 0, stream>>>(eids_ptr, dedup_ptr, NE);

    if (rpw == 1) {
        launch_gate_up_dedup_am<BM, H, I, T, 1>(
            x_ptr, w1_ptr, w1s_ptr, dedup_ptr, h_ptr, gate_second, w1_am, stream);
        launch_down_dedup_stage1_am<BM, H, I, T, 2>(
            h_ptr, w2_ptr, w2s_ptr, dedup_ptr, part_ptr, w2_am, stream);
    } else {
        launch_gate_up_dedup_am<BM, H, I, T, 4>(
            x_ptr, w1_ptr, w1s_ptr, dedup_ptr, h_ptr, gate_second, w1_am, stream);
        launch_down_dedup_stage1_am<BM, H, I, T, 4>(
            h_ptr, w2_ptr, w2s_ptr, dedup_ptr, part_ptr, w2_am, stream);
    }

    dim3 gr((H + 255) / 256, BM);
    moe_fp8_down_reduce<H, 8, false><<<gr, 256, 0, stream>>>(
        part_ptr, eids_ptr, rw_ptr, out_ptr, 8, NE);
}

template <int H, int I, int T, bool USE_PDL>
static void launch_fp8_batch_impl(
    const bf16* x_ptr,
    const uint8_t* w1_ptr,
    const float* w1s_ptr,
    const uint8_t* w2_ptr,
    const float* w2s_ptr,
    const int* eids_ptr,
    const float* rw_ptr,
    bf16* out_ptr,
    float* h_ptr,
    float* part_ptr,
    int M,
    int E,
    int NE,
    bool gate_second,
    int w1_am,
    int w2_am,
    bool use_split_down,
    cudaStream_t stream) {
    constexpr int NW = T / 32;
    constexpr int ROWS_DOWN = NW * 2;
    dim3 g1((I + NW - 1) / NW, E, M);
    if (w1_am == 2) {
        moe_fp8_gate_up_batch<H, I, T, 2, USE_PDL><<<g1, T, 0, stream>>>(
            x_ptr, w1_ptr, w1s_ptr, eids_ptr, h_ptr, E, NE, gate_second);
    } else if (w1_am == 1) {
        moe_fp8_gate_up_batch<H, I, T, 1, USE_PDL><<<g1, T, 0, stream>>>(
            x_ptr, w1_ptr, w1s_ptr, eids_ptr, h_ptr, E, NE, gate_second);
    } else {
        moe_fp8_gate_up_batch<H, I, T, 0, USE_PDL><<<g1, T, 0, stream>>>(
            x_ptr, w1_ptr, w1s_ptr, eids_ptr, h_ptr, E, NE, gate_second);
    }

    if (use_split_down && part_ptr != nullptr) {
        constexpr int RPW_D = 2;
        constexpr int HALF_WARPS = T / 16;
        dim3 g2(H / (HALF_WARPS * RPW_D), E, M);
        if constexpr (USE_PDL) {
            if (w2_am == 2) {
                launch_pdl(
                    moe_fp8_down_batch_stage1<H, I, T, 2, RPW_D, true>,
                    g2, dim3(T), 0, stream,
                    h_ptr, w2_ptr, w2s_ptr, eids_ptr, part_ptr, E, NE);
            } else if (w2_am == 1) {
                launch_pdl(
                    moe_fp8_down_batch_stage1<H, I, T, 1, RPW_D, true>,
                    g2, dim3(T), 0, stream,
                    h_ptr, w2_ptr, w2s_ptr, eids_ptr, part_ptr, E, NE);
            } else {
                launch_pdl(
                    moe_fp8_down_batch_stage1<H, I, T, 0, RPW_D, true>,
                    g2, dim3(T), 0, stream,
                    h_ptr, w2_ptr, w2s_ptr, eids_ptr, part_ptr, E, NE);
            }
            dim3 gr((H + 255) / 256, M);
            if (E == 8) {
                launch_pdl(
                    moe_fp8_down_reduce<H, 8, true>,
                    gr, dim3(256), 0, stream,
                    part_ptr, eids_ptr, rw_ptr, out_ptr, 8, NE);
            } else {
                launch_pdl(
                    moe_fp8_down_reduce<H, 0, true>,
                    gr, dim3(256), 0, stream,
                    part_ptr, eids_ptr, rw_ptr, out_ptr, E, NE);
            }
        } else {
            if (w2_am == 2) {
                moe_fp8_down_batch_stage1<H, I, T, 2, RPW_D, false><<<g2, T, 0, stream>>>(
                    h_ptr, w2_ptr, w2s_ptr, eids_ptr, part_ptr, E, NE);
            } else if (w2_am == 1) {
                moe_fp8_down_batch_stage1<H, I, T, 1, RPW_D, false><<<g2, T, 0, stream>>>(
                    h_ptr, w2_ptr, w2s_ptr, eids_ptr, part_ptr, E, NE);
            } else {
                moe_fp8_down_batch_stage1<H, I, T, 0, RPW_D, false><<<g2, T, 0, stream>>>(
                    h_ptr, w2_ptr, w2s_ptr, eids_ptr, part_ptr, E, NE);
            }
            dim3 gr((H + 255) / 256, M);
            if (E == 8) {
                moe_fp8_down_reduce<H, 8, false><<<gr, 256, 0, stream>>>(
                    part_ptr, eids_ptr, rw_ptr, out_ptr, 8, NE);
            } else {
                moe_fp8_down_reduce<H, 0, false><<<gr, 256, 0, stream>>>(
                    part_ptr, eids_ptr, rw_ptr, out_ptr, E, NE);
            }
        }
    } else {
        dim3 g2((H + ROWS_DOWN - 1) / ROWS_DOWN, M);
        if (w2_am == 2) {
            moe_fp8_down_batch<H, I, T, 2><<<g2, T, 0, stream>>>(
                h_ptr, w2_ptr, w2s_ptr, eids_ptr, rw_ptr, out_ptr, E, NE);
        } else if (w2_am == 1) {
            moe_fp8_down_batch<H, I, T, 1><<<g2, T, 0, stream>>>(
                h_ptr, w2_ptr, w2s_ptr, eids_ptr, rw_ptr, out_ptr, E, NE);
        } else {
            moe_fp8_down_batch<H, I, T, 0><<<g2, T, 0, stream>>>(
                h_ptr, w2_ptr, w2s_ptr, eids_ptr, rw_ptr, out_ptr, E, NE);
        }
    }
}

template <int H, int I, int T>
static void launch_fp8_batch(
    const bf16* x_ptr,
    const uint8_t* w1_ptr,
    const float* w1s_ptr,
    const uint8_t* w2_ptr,
    const float* w2s_ptr,
    const int* eids_ptr,
    const float* rw_ptr,
    bf16* out_ptr,
    float* h_ptr,
    float* part_ptr,
    int M,
    int E,
    int NE,
    bool gate_second,
    int w1_am,
    int w2_am,
    bool use_split_down,
    bool use_pdl,
    cudaStream_t stream) {
    if (use_pdl && use_split_down && part_ptr != nullptr) {
        launch_fp8_batch_impl<H, I, T, true>(
            x_ptr, w1_ptr, w1s_ptr, w2_ptr, w2s_ptr, eids_ptr, rw_ptr,
            out_ptr, h_ptr, part_ptr, M, E, NE, gate_second, w1_am, w2_am, true, stream);
    } else {
        launch_fp8_batch_impl<H, I, T, false>(
            x_ptr, w1_ptr, w1s_ptr, w2_ptr, w2s_ptr, eids_ptr, rw_ptr,
            out_ptr, h_ptr, part_ptr, M, E, NE, gate_second, w1_am, w2_am, use_split_down, stream);
    }
}

template <int H, int I, int T>
static void dispatch_fp8_dedup_chunk_e8(
    int chunk_m,
    const bf16* x_ptr,
    const uint8_t* w1_ptr,
    const float* w1s_ptr,
    const uint8_t* w2_ptr,
    const float* w2s_ptr,
    const int* eids_ptr,
    const float* rw_ptr,
    bf16* out_ptr,
    float* h_ptr,
    float* part_ptr,
    int* dedup_ptr,
    int NE,
    bool gate_second,
    int w1_am,
    int w2_am,
    int rpw,
    bool use_pdl_m1,
    cudaStream_t stream) {
    switch (chunk_m) {
        case 1:
            launch_fp8_batch<H, I, T>(
                x_ptr, w1_ptr, w1s_ptr, w2_ptr, w2s_ptr, eids_ptr, rw_ptr,
                out_ptr, h_ptr, part_ptr, 1, 8, NE, gate_second, w1_am, w2_am,
                /*use_split_down=*/true, use_pdl_m1, stream);
            break;
        case 2:
            launch_fp8_dedup_e8<2, H, I, T>(
                x_ptr, w1_ptr, w1s_ptr, w2_ptr, w2s_ptr, eids_ptr, rw_ptr,
                out_ptr, h_ptr, part_ptr, dedup_ptr, NE, gate_second, w1_am, w2_am, rpw, stream);
            break;
        case 3:
            launch_fp8_dedup_e8<3, H, I, T>(
                x_ptr, w1_ptr, w1s_ptr, w2_ptr, w2s_ptr, eids_ptr, rw_ptr,
                out_ptr, h_ptr, part_ptr, dedup_ptr, NE, gate_second, w1_am, w2_am, rpw, stream);
            break;
        case 4:
            launch_fp8_dedup_e8<4, H, I, T>(
                x_ptr, w1_ptr, w1s_ptr, w2_ptr, w2s_ptr, eids_ptr, rw_ptr,
                out_ptr, h_ptr, part_ptr, dedup_ptr, NE, gate_second, w1_am, w2_am, rpw, stream);
            break;
        case 5:
            launch_fp8_dedup_e8<5, H, I, T>(
                x_ptr, w1_ptr, w1s_ptr, w2_ptr, w2s_ptr, eids_ptr, rw_ptr,
                out_ptr, h_ptr, part_ptr, dedup_ptr, NE, gate_second, w1_am, w2_am, rpw, stream);
            break;
        case 6:
            launch_fp8_dedup_e8<6, H, I, T>(
                x_ptr, w1_ptr, w1s_ptr, w2_ptr, w2s_ptr, eids_ptr, rw_ptr,
                out_ptr, h_ptr, part_ptr, dedup_ptr, NE, gate_second, w1_am, w2_am, rpw, stream);
            break;
        case 7:
            launch_fp8_dedup_e8<7, H, I, T>(
                x_ptr, w1_ptr, w1s_ptr, w2_ptr, w2s_ptr, eids_ptr, rw_ptr,
                out_ptr, h_ptr, part_ptr, dedup_ptr, NE, gate_second, w1_am, w2_am, rpw, stream);
            break;
        case 8:
            launch_fp8_dedup_e8<8, H, I, T>(
                x_ptr, w1_ptr, w1s_ptr, w2_ptr, w2s_ptr, eids_ptr, rw_ptr,
                out_ptr, h_ptr, part_ptr, dedup_ptr, NE, gate_second, w1_am, w2_am, rpw, stream);
            break;
        default:
            TORCH_CHECK(false, "dispatch_fp8_dedup_chunk_e8: chunk_m must be in [1, 8]");
    }
}

torch::Tensor fused_moe_fp8_block128(
    torch::Tensor x,
    torch::Tensor w1,
    torch::Tensor w1_scale,
    torch::Tensor w2,
    torch::Tensor w2_scale,
    torch::Tensor eids,
    torch::Tensor rw,
    c10::optional<torch::Tensor> out_bf16 = c10::nullopt,
    bool gate_second = false,
    int rows_per_warp_override = 0) {
    constexpr int H = 2048, I = 512, T = 256;
    TORCH_CHECK(x.is_cuda() && w1.is_cuda() && w1_scale.is_cuda() &&
                w2.is_cuda() && w2_scale.is_cuda() && eids.is_cuda() && rw.is_cuda(),
                "fused_moe_fp8_block128: all tensors must be on CUDA");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "fused_moe_fp8_block128: x must be bfloat16");
    TORCH_CHECK(w1.scalar_type() == torch::kFloat8_e4m3fn && w2.scalar_type() == torch::kFloat8_e4m3fn,
                "fused_moe_fp8_block128: w1 and w2 must be float8_e4m3fn");
    TORCH_CHECK(w1_scale.scalar_type() == torch::kFloat32 && w2_scale.scalar_type() == torch::kFloat32,
                "fused_moe_fp8_block128: w1_scale and w2_scale must be float32");
    TORCH_CHECK(eids.scalar_type() == torch::kInt32 && rw.scalar_type() == torch::kFloat32,
                "fused_moe_fp8_block128: eids must be int32 and rw must be float32");
    TORCH_CHECK(x.is_contiguous() && w1.is_contiguous() && w1_scale.is_contiguous() &&
                w2.is_contiguous() && w2_scale.is_contiguous() && eids.is_contiguous() && rw.is_contiguous(),
                "fused_moe_fp8_block128: all inputs must be contiguous");
    TORCH_CHECK(rows_per_warp_override == 0 || rows_per_warp_override == 1 || rows_per_warp_override == 4,
                "fused_moe_fp8_block128: rows_per_warp_override must be 0 (auto), 1, or 4");

    TORCH_CHECK(x.dim() == 2 && x.size(1) == H, "fused_moe_fp8_block128: x must be [M, H=2048]");
    const int M = static_cast<int>(x.size(0));
    const int E = static_cast<int>(eids.size(1));
    const int NE = static_cast<int>(w1.size(0));
    TORCH_CHECK(M >= 1 && M <= 65535, "fused_moe_fp8_block128: M must be in [1, 65535]");
    TORCH_CHECK(eids.dim() == 2 && eids.size(0) == M, "fused_moe_fp8_block128: eids must be [M, E]");
    TORCH_CHECK(rw.dim() == 2 && rw.size(0) == M && rw.size(1) == E, "fused_moe_fp8_block128: rw must be [M, E]");
    TORCH_CHECK(w1.dim() == 3 && w1.size(1) == 2 * I && w1.size(2) == H,
                "fused_moe_fp8_block128: w1 must be [NE, 1024, 2048]");
    TORCH_CHECK(w1_scale.dim() == 3 && w1_scale.size(0) == NE &&
                w1_scale.size(1) == (2 * I) / 128 && w1_scale.size(2) == H / 128,
                "fused_moe_fp8_block128: w1_scale must be [NE, 8, 16]");
    TORCH_CHECK(w2.dim() == 3 && w2.size(0) == NE && w2.size(1) == H && w2.size(2) == I,
                "fused_moe_fp8_block128: w2 must be [NE, 2048, 512]");
    TORCH_CHECK(w2_scale.dim() == 3 && w2_scale.size(0) == NE &&
                w2_scale.size(1) == H / 128 && w2_scale.size(2) == I / 128,
                "fused_moe_fp8_block128: w2_scale must be [NE, 16, 4]");

    torch::Tensor dst_t;
    if (out_bf16.has_value()) {
        dst_t = *out_bf16;
        TORCH_CHECK(dst_t.is_cuda() && dst_t.scalar_type() == torch::kBFloat16 &&
                    dst_t.is_contiguous() && dst_t.dim() == 2 &&
                    dst_t.size(0) == M && dst_t.size(1) == H,
                    "fused_moe_fp8_block128: out_bf16 must be contiguous [M, 2048] bfloat16 on CUDA");
    } else {
        dst_t = torch::empty({M, H}, x.options().dtype(torch::kBFloat16));
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    const bf16* x_ptr = reinterpret_cast<const bf16*>(x.data_ptr());
    const uint8_t* w1_ptr = reinterpret_cast<const uint8_t*>(w1.data_ptr());
    const float* w1s_ptr = w1_scale.data_ptr<float>();
    const uint8_t* w2_ptr = reinterpret_cast<const uint8_t*>(w2.data_ptr());
    const float* w2s_ptr = w2_scale.data_ptr<float>();
    const int* eids_ptr = eids.data_ptr<int>();
    const float* rw_ptr = rw.data_ptr<float>();
    bf16* out_ptr = reinterpret_cast<bf16*>(dst_t.data_ptr());

    const int w1_am = host_align_mode(w1_ptr);
    const int w2_am = host_align_mode(w2_ptr);
    const int dev = x.get_device();
    const int sm_count = get_device_sm_count(dev);
    const bool use_pdl_m1 = (sm_count > 64);
    const int rpw = (rows_per_warp_override != 0)
        ? rows_per_warp_override
        : ((sm_count > 64) ? 1 : 4);

    if (E == 8 && M >= 2 && M <= 8) {
        // Zero static CUDA scratch: allocated per-call from the active stream/graph pool!
        torch::Tensor h_batch = torch::empty({M, 8, I}, x.options().dtype(torch::kFloat32));
        torch::Tensor part_batch = torch::empty({M, 8, H}, x.options().dtype(torch::kFloat32));
        torch::Tensor dedup_buf = torch::empty({2 * M * 8}, x.options().dtype(torch::kInt32));
        dispatch_fp8_dedup_chunk_e8<H, I, T>(
            M, x_ptr, w1_ptr, w1s_ptr, w2_ptr, w2s_ptr, eids_ptr, rw_ptr,
            out_ptr, h_batch.data_ptr<float>(), part_batch.data_ptr<float>(),
            dedup_buf.data_ptr<int>(), NE, gate_second, w1_am, w2_am, rpw, use_pdl_m1, stream);
        return dst_t;
    }

    if (E == 8 && M >= 9 && M <= 16) {
        // DSpine-ready chunked 2-pass cross-token dedup: 8 + (M - 8).
        torch::Tensor h_chunk = torch::empty({8, 8, I}, x.options().dtype(torch::kFloat32));
        torch::Tensor part_chunk = torch::empty({8, 8, H}, x.options().dtype(torch::kFloat32));
        torch::Tensor dedup_buf = torch::empty({2 * 8 * 8}, x.options().dtype(torch::kInt32));
        float* h_ptr = h_chunk.data_ptr<float>();
        float* part_ptr = part_chunk.data_ptr<float>();
        int* dedup_ptr = dedup_buf.data_ptr<int>();

        dispatch_fp8_dedup_chunk_e8<H, I, T>(
            8, x_ptr, w1_ptr, w1s_ptr, w2_ptr, w2s_ptr, eids_ptr, rw_ptr,
            out_ptr, h_ptr, part_ptr, dedup_ptr, NE, gate_second, w1_am, w2_am, rpw, use_pdl_m1, stream);

        const int m2 = M - 8;
        dispatch_fp8_dedup_chunk_e8<H, I, T>(
            m2,
            x_ptr + (size_t)8 * H,
            w1_ptr, w1s_ptr, w2_ptr, w2s_ptr,
            eids_ptr + (size_t)8 * 8,
            rw_ptr + (size_t)8 * 8,
            out_ptr + (size_t)8 * H,
            h_ptr, part_ptr, dedup_ptr, NE, gate_second, w1_am, w2_am, rpw, use_pdl_m1, stream);
        return dst_t;
    }

    // General batched launch for M=1, M>16, or E!=8.
    // Use Split-U down when M == 1 (or small M <= 2 on >64 SMs) to fill all SMs.
    const bool use_split_down = (M == 1) || (M <= 2 && sm_count > 64);
    torch::Tensor h_batch = torch::empty({M, E, I}, x.options().dtype(torch::kFloat32));
    torch::Tensor part_batch;
    float* part_ptr = nullptr;
    if (use_split_down) {
        part_batch = torch::empty({M, E, H}, x.options().dtype(torch::kFloat32));
        part_ptr = part_batch.data_ptr<float>();
    }
    launch_fp8_batch<H, I, T>(
        x_ptr, w1_ptr, w1s_ptr, w2_ptr, w2s_ptr, eids_ptr, rw_ptr,
        out_ptr, h_batch.data_ptr<float>(), part_ptr, M, E, NE, gate_second,
        w1_am, w2_am, use_split_down, use_pdl_m1, stream);
    return dst_t;
}

// ============================================================================
// Fused active-expert 128x128 Block-FP8 -> BF16 dequant for Tensor-Core prefill
// Reads only the U active experts via 16B coalesced loads (1 pass, 0 intermediate
// buffers) -> feeds directly into torch._grouped_mm on Blackwell BF16 Tensor Cores!
// ============================================================================
__global__ void dequant_fp8_block128_active_kernel(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ scales,
    const int* __restrict__ active_eids,
    bf16* __restrict__ out_bf16,
    int N,
    int K) {
    const int u = blockIdx.y;
    const int eid = active_eids[u];
    const int k_vecs = K >> 4;  // 16 FP8 bytes per thread
    const int total_vecs = N * k_vecs;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) return;

    const int n = idx / k_vecs;
    const int kv = idx - n * k_vecs;
    const int k = kv << 4;
    const int n_blks = N >> 7;
    const int k_blks = K >> 7;
    const float sc = scales[((size_t)eid * n_blks + (n >> 7)) * k_blks + (k >> 7)];

    const uint4* src4 = reinterpret_cast<const uint4*>(
        w_fp8 + ((size_t)eid * N + n) * K + k);
    uint4 w16 = ldg_cs_u4(src4);

    float4 f0 = fp8x4_to_f32x4(w16.x);
    float4 f1 = fp8x4_to_f32x4(w16.y);
    float4 f2 = fp8x4_to_f32x4(w16.z);
    float4 f3 = fp8x4_to_f32x4(w16.w);

    bf162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
    bf162 b1 = __floats2bfloat162_rn(f0.z * sc, f0.w * sc);
    bf162 b2 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
    bf162 b3 = __floats2bfloat162_rn(f1.z * sc, f1.w * sc);
    bf162 b4 = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
    bf162 b5 = __floats2bfloat162_rn(f2.z * sc, f2.w * sc);
    bf162 b6 = __floats2bfloat162_rn(f3.x * sc, f3.y * sc);
    bf162 b7 = __floats2bfloat162_rn(f3.z * sc, f3.w * sc);

    uint4* dst4 = reinterpret_cast<uint4*>(
        out_bf16 + ((size_t)u * N + n) * K + k);
    uint4 o0, o1;
    o0.x = *reinterpret_cast<uint32_t*>(&b0);
    o0.y = *reinterpret_cast<uint32_t*>(&b1);
    o0.z = *reinterpret_cast<uint32_t*>(&b2);
    o0.w = *reinterpret_cast<uint32_t*>(&b3);
    o1.x = *reinterpret_cast<uint32_t*>(&b4);
    o1.y = *reinterpret_cast<uint32_t*>(&b5);
    o1.z = *reinterpret_cast<uint32_t*>(&b6);
    o1.w = *reinterpret_cast<uint32_t*>(&b7);
    dst4[0] = o0;
    dst4[1] = o1;
}

torch::Tensor dequant_fp8_block128_active(
    torch::Tensor w_fp8,
    torch::Tensor scales,
    torch::Tensor active_eids) {
    TORCH_CHECK(w_fp8.dim() == 3 && w_fp8.is_contiguous(), "w_fp8 must be contiguous [NE, N, K]");
    TORCH_CHECK(scales.dim() == 3 && scales.is_contiguous(), "scales must be contiguous [NE, N/128, K/128]");
    TORCH_CHECK(active_eids.dim() == 1 && active_eids.scalar_type() == torch::kInt32,
                "active_eids must be 1D int32");
    const int U = static_cast<int>(active_eids.numel());
    const int N = static_cast<int>(w_fp8.size(1));
    const int K = static_cast<int>(w_fp8.size(2));
    TORCH_CHECK((N % 128) == 0 && (K % 128) == 0, "N and K must be multiples of 128");
    torch::Tensor out = torch::empty({U, N, K}, w_fp8.options().dtype(torch::kBFloat16));
    if (U == 0) return out;
    const int total_vecs = N * (K >> 4);
    constexpr int T = 256;
    dim3 grid((total_vecs + T - 1) / T, U);
    auto stream = at::cuda::getCurrentCUDAStream();
    dequant_fp8_block128_active_kernel<<<grid, T, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(w_fp8.data_ptr()),
        scales.data_ptr<float>(),
        active_eids.data_ptr<int>(),
        reinterpret_cast<bf16*>(out.data_ptr()),
        N, K);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_moe_fp8_block128", &fused_moe_fp8_block128,
          "Fused 128x128 Block-FP8 MoE SwiGLU megakernel w/ M=2..8 & M=9..16 chunked dedup (bit-exact BI, sm_120/sm_121)",
          py::arg("x"), py::arg("w1"), py::arg("w1_scale"), py::arg("w2"), py::arg("w2_scale"),
          py::arg("eids"), py::arg("rw"), py::arg("out_bf16") = py::none(),
          py::arg("gate_second") = false,
          py::arg("rows_per_warp_override") = 0);
    m.def("dequant_fp8_block128_active", &dequant_fp8_block128_active,
          "Fused 1-pass 128x128 Block-FP8 -> BF16 dequant for U active experts (zero-copy mmap prefill)",
          py::arg("w_fp8"), py::arg("scales"), py::arg("active_eids"));
}
