// Fused W4A16/BF16 NVFP4 MoE expert SwiGLU megakernel — Qwen4-35B-A3B-NVFP4, sm_120 / sm_121.
//
// Reads ModelOpt NVFP4 checkpoint / vLLM ModelOptNvFp4FusedMoE expert tensors directly:
//   x        [M, H=2048]          bfloat16  (exact BF16 activations -> W4A16/BF16!)
//   w1       [NE, 2I=1024, 1024]  uint8     (2 E2M1 FP4 nibbles/byte: low=even k, high=odd k+1)
//   w1_s     [NE, 1024, 128]      float8_e4m3fn (group-16 block scales, swizzled OR linear)
//   w1_s2    [NE]                 float32   (per-expert global decode multiplier)
//   w2       [NE, H=2048, 256]    uint8     (512 FP4 elements packed into 256 bytes)
//   w2_s     [NE, 2048, 32]       float8_e4m3fn (group-16 block scales, swizzled OR linear)
//   w2_s2    [NE]                 float32   (per-expert global decode multiplier)
//   w_real[e, row, k] = e2m1(nibble) * fp8_e4m3(scale_linear[e, row, k / 16]) * scale_2[e]
//   gu = w1_real[eid] @ x,  h = silu(gate) * up,  out += rw[e] * (w2_real[eid] @ h)
//
// Vectorized Blackwell sm_120 / sm_121 architecture (mirroring fused_moe_fp8.cu):
//   - ZERO K-LOOP in BOTH gate_up AND down_proj!
//       * w1 (K=2048 = 1024B/row): each of 32 warp lanes loads 1x 32B (64 FP4) via 256-bit
//         streaming ld.global.nc.L1::evict_first.L2::evict_first.v8.b32 + 1x uint32_t (4 E4M3 scales).
//       * w2 (K=512 = 256B/row): each of 16 half-warp lanes loads 1x 16B (32 FP4) via 128-bit
//         streaming ld.global.nc.L1::evict_first.L2::evict_first.v4.b32 + 1x uint16_t (2 E4M3 scales).
//   - Dual-path E2M1 hardware decode (auto-selected at compile time):
//       * Blackwell sm_120a / sm_121a / sm_100a (__CUDA_ARCH_FEAT_SM120_ALL / SM121_ALL / SM100_ALL):
//         native 1-instruction hardware cvt.rn.f16x2.e2m1x2 (F2FP.F16.E2M1.UNPACK_B) with zero
//         64.0f factor, fused single-SMEM-pass gate+up half2 __hfma2 (2x SIMD throughput) per
//         group-16 + exact FP32 group-scale accumulation, outer-m active-token loop (low regs,
//         0 spills, <= 8 KB down SMEM), 100% bit-exact batch invariance.
//       * Plain non-a sm_120 / sm_121 fallback: exact 6-op branchless E2M1 -> E4M3FN (* 2^-6) ->
//         cvt.rn.f16x2.e4m3x2 -> FP32 hardware decode with 64.0f folded into scale_2.
//   - Supports BOTH scales_swizzled=true (in-place CUTLASS/FlashInfer swizzle_blockscale,
//     ZERO extra memory!) AND scales_swizzled=false (linear), 100% bit-identical.
//   - Static BF16 XOR-swizzled swiz8 SMEM (0-way bank conflict on STS.128 & LDS.128,
//     <= 32 KB even at BM=8 -> 3 CTAs/SM, zero dynamic SMEM / cudaFuncSetAttribute).
//   - Warp-parallel __match_any_sync + __popc moe_nvfp4_dedup_e8 (M=2..8, and 2-chunk
//     8 + (M-8) for DSpine-ready M=9..16).
//   - Split-U 2-stage down_dedup_stage1 + fixed-slot-order down_reduce (zero atomics,
//     100% bit-exact batch invariance, zero static buffers -> 100% multi-pool CUDA-graph safe!).
//   - sm_count-adaptive ROWS_PER_WARP (1 on sm_count > 64, 4 on sm_count <= 64) &
//     RPW_D (2 on sm_count > 64, 4 on sm_count <= 64).
//   - Compile-time Blackwell PDL (USE_PDL) on M=1 (sm_count > 64).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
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

template <int ALIGN_MODE>
__device__ __forceinline__ uint4 ldg_128_t(const void* ptr) {
    if constexpr (ALIGN_MODE >= 1) {
        return ldg_cs_u4(reinterpret_cast<const uint4*>(ptr));
    } else {
        const uint2* p2 = reinterpret_cast<const uint2*>(ptr);
        uint2 a = ldg_cs_u2(p2);
        uint2 b = ldg_cs_u2(p2 + 1);
        return make_uint4(a.x, a.y, b.x, b.y);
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

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define SYLPH_NVFP4_NATIVE_CVT 1
#else
#define SYLPH_NVFP4_NATIVE_CVT 0
#endif

#if SYLPH_NVFP4_NATIVE_CVT
__device__ __forceinline__ void e2m1x8_to_f16x2x4(
    uint32_t w, __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
    uint32_t r0, r1, r2, r3;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(w));
    h0 = *reinterpret_cast<__half2*>(&r0);
    h1 = *reinterpret_cast<__half2*>(&r1);
    h2 = *reinterpret_cast<__half2*>(&r2);
    h3 = *reinterpret_cast<__half2*>(&r3);
}

__device__ __forceinline__ uint4 bf16x8_to_f16x8(uint4 raw) {
    const bf162* b = reinterpret_cast<const bf162*>(&raw);
    uint4 out;
    __half2* h = reinterpret_cast<__half2*>(&out);
    h[0] = __float22half2_rn(__bfloat1622float2(b[0]));
    h[1] = __float22half2_rn(__bfloat1622float2(b[1]));
    h[2] = __float22half2_rn(__bfloat1622float2(b[2]));
    h[3] = __float22half2_rn(__bfloat1622float2(b[3]));
    return out;
}

__device__ __forceinline__ uint4 f32x8_to_f16x8(float4 a, float4 b) {
    uint4 out;
    __half2* h = reinterpret_cast<__half2*>(&out);
    h[0] = __float22half2_rn(make_float2(a.x, a.y));
    h[1] = __float22half2_rn(make_float2(a.z, a.w));
    h[2] = __float22half2_rn(make_float2(b.x, b.y));
    h[3] = __float22half2_rn(make_float2(b.z, b.w));
    return out;
}

__device__ __forceinline__ __half2 zero_half2() {
    uint32_t z = 0u;
    return *reinterpret_cast<__half2*>(&z);
}
#endif

__device__ __forceinline__ float nvfp4_global_scale(float s2) {
#if SYLPH_NVFP4_NATIVE_CVT
    return s2;
#else
    return __fmul_rn(s2, 64.0f);
#endif
}

__device__ __forceinline__ uint4 stage_x_w1(uint4 raw) {
#if SYLPH_NVFP4_NATIVE_CVT
    return bf16x8_to_f16x8(raw);
#else
    return raw;
#endif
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

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t w2) {
    __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(w2), __NV_E4M3);
    return __half22float2(__half2(h));
}

__device__ __forceinline__ void e2m1x8_to_f32x4_even_odd_scaled(
    uint32_t w, float4& ev, float4& od) {
    // Exact 6-op branchless E2M1x8 -> 2x E4M3FNx4 (* 2^-6) -> 2x float4 (even, odd):
    //   nibble (s e1 e0 m0) -> E4M3FN byte (s 0 0 e1 e0 m0 0 0) = e2m1(nibble) * 2^-6
    // Exact for all 16 values including 0.0 and subnormal 0.5 (E4M3 subnormal 4/8 * 2^-6).
    // Low nibbles [n0, n2, n4, n6] -> ev; high nibbles [n1, n3, n5, n7] -> od.
    // Exact power-of-2 factor 64.0f is folded once into per-expert scale_2 after reduction.
    const uint32_t fp8_ev = ((w & 0x08080808u) << 4) | ((w & 0x07070707u) << 2);
    const uint32_t fp8_od = (w & 0x80808080u) | ((w & 0x70707070u) >> 2);
    ev = fp8x4_to_f32x4(fp8_ev);
    od = fp8x4_to_f32x4(fp8_od);
}

__device__ __forceinline__ int swiz8(int idx) {
    // Exact involution on every 8-vec (128B) chunk: chunk*8 + (c ^ (chunk & 7)).
    // Eliminates 100% of SMEM bank conflicts on BOTH STS.128 and LDS.128 for:
    //   - sx[256] uint4 (4 KB BF16 x vector, 8 uint4 per warp lane in w1)
    //   - sh[128] float4 (2 KB FP32 h vector, 8 float4 per half-warp lane in w2)
    return idx ^ ((idx >> 3) & 7);
}

__device__ __forceinline__ uint32_t load_w1_scale4(
    const uint8_t* __restrict__ w1s_e, int row, int lane, bool scales_swizzled) {
    // w1_s has logical shape [NE, 1024, 128] (K_sf = 128, K_sf/4 = 32).
    // For swizzle_blockscale [NE, N/128, K_sf/4, 32, 4, 4], the 4 group-16 scales for
    // (row, kt=lane) are contiguous as ONE uint32_t at sf_idx4.
    const int idx4 = scales_swizzled
        ? ((((row >> 7) * 32 + lane) << 7) + ((row & 31) << 2) + ((row >> 5) & 3))
        : ((row << 5) + lane);
    return __ldg(reinterpret_cast<const uint32_t*>(w1s_e) + idx4);
}

__device__ __forceinline__ uint16_t load_w2_scale2(
    const uint8_t* __restrict__ w2s_e, int row, int hlane, bool scales_swizzled) {
    // w2_s has logical shape [NE, 2048, 32] (K_sf = 32, K_sf/4 = 8).
    // Half-warp lane hlane covers 32 FP4 elements = 2 group-16 scales (kt = hlane>>1, half = hlane&1).
    const int idx2 = scales_swizzled
        ? ((((((row >> 7) * 8 + (hlane >> 1)) << 7) + ((row & 31) << 2) + ((row >> 5) & 3)) << 1)
           + (hlane & 1))
        : ((row << 4) + hlane);
    return __ldg(reinterpret_cast<const uint16_t*>(w2s_e) + idx2);
}

__device__ __forceinline__ float silu_mul_rn(float g, float u) {
    return __fmul_rn(__fdividef(g, __fadd_rn(1.f, __expf(-g))), u);
}

// Dot of 64 NVFP4 weights (u32x8 = 4 groups of 16, scales sc4) against swiz8 SMEM.
__device__ __forceinline__ float dot64_nvfp4_bf16_smem_swiz_rn(
    const u32x8& w32, float4 sc4, const uint4* __restrict__ smem_base, int lane) {
    const float sc[4] = {sc4.x, sc4.y, sc4.z, sc4.w};
    const uint4* sx_lane = smem_base + (lane << 3);
    const int mask = lane & 7;
    float acc = 0.f;
#if SYLPH_NVFP4_NATIVE_CVT
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        __half2 sub = zero_half2();
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int c = (g << 1) + p;
            __half2 w0, w1, w2, w3;
            e2m1x8_to_f16x2x4(w32.v[c], w0, w1, w2, w3);
            uint4 raw = sx_lane[c ^ mask];
            const __half2* x2 = reinterpret_cast<const __half2*>(&raw);
            sub = __hfma2(w0, x2[0], sub);
            sub = __hfma2(w1, x2[1], sub);
            sub = __hfma2(w2, x2[2], sub);
            sub = __hfma2(w3, x2[3], sub);
        }
        float2 sf = __half22float2(sub);
        acc = __fmaf_rn(__fadd_rn(sf.x, sf.y), sc[g], acc);
    }
    return acc;
#else
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        float sub0 = 0.f, sub1 = 0.f;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int c = (g << 1) + p;
            float4 w_ev, w_od;
            e2m1x8_to_f32x4_even_odd_scaled(w32.v[c], w_ev, w_od);
            uint4 raw = sx_lane[c ^ mask];
            const bf162* b2 = reinterpret_cast<const bf162*>(&raw);
            float2 f0 = __bfloat1622float2(b2[0]);
            float2 f1 = __bfloat1622float2(b2[1]);
            float2 f2 = __bfloat1622float2(b2[2]);
            float2 f3 = __bfloat1622float2(b2[3]);
            sub0 = __fmaf_rn(w_ev.x, f0.x, sub0);
            sub1 = __fmaf_rn(w_od.x, f0.y, sub1);
            sub0 = __fmaf_rn(w_ev.y, f1.x, sub0);
            sub1 = __fmaf_rn(w_od.y, f1.y, sub1);
            sub0 = __fmaf_rn(w_ev.z, f2.x, sub0);
            sub1 = __fmaf_rn(w_od.z, f2.y, sub1);
            sub0 = __fmaf_rn(w_ev.w, f3.x, sub0);
            sub1 = __fmaf_rn(w_od.w, f3.y, sub1);
        }
        acc = __fmaf_rn(__fadd_rn(sub0, sub1), sc[g], acc);
    }
    return acc;
#endif
}

#if SYLPH_NVFP4_NATIVE_CVT
// Fused single-SMEM-pass gate+up dot64: halves LDS.128 while staying bit-identical to dot64.
__device__ __forceinline__ void dot64_nvfp4_gate_up_smem_swiz_rn(
    const u32x8& gw, float4 sg4, const u32x8& uw, float4 su4,
    const uint4* __restrict__ smem_base, int lane, float& g_out, float& u_out) {
    const float sg[4] = {sg4.x, sg4.y, sg4.z, sg4.w};
    const float su[4] = {su4.x, su4.y, su4.z, su4.w};
    const uint4* sx_lane = smem_base + (lane << 3);
    const int mask = lane & 7;
    float ga = 0.f, ua = 0.f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        __half2 gsub = zero_half2();
        __half2 usub = zero_half2();
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int c = (g << 1) + p;
            __half2 wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3;
            e2m1x8_to_f16x2x4(gw.v[c], wg0, wg1, wg2, wg3);
            e2m1x8_to_f16x2x4(uw.v[c], wu0, wu1, wu2, wu3);
            uint4 raw = sx_lane[c ^ mask];
            const __half2* x2 = reinterpret_cast<const __half2*>(&raw);
            gsub = __hfma2(wg0, x2[0], gsub);
            gsub = __hfma2(wg1, x2[1], gsub);
            gsub = __hfma2(wg2, x2[2], gsub);
            gsub = __hfma2(wg3, x2[3], gsub);
            usub = __hfma2(wu0, x2[0], usub);
            usub = __hfma2(wu1, x2[1], usub);
            usub = __hfma2(wu2, x2[2], usub);
            usub = __hfma2(wu3, x2[3], usub);
        }
        float2 sfg = __half22float2(gsub);
        float2 sfu = __half22float2(usub);
        ga = __fmaf_rn(__fadd_rn(sfg.x, sfg.y), sg[g], ga);
        ua = __fmaf_rn(__fadd_rn(sfu.x, sfu.y), su[g], ua);
    }
    g_out = ga;
    u_out = ua;
}
#endif

// Dot of 32 NVFP4 weights (uint4 = 2 groups of 16, scales sc2) against swiz8 SMEM.
__device__ __forceinline__ float dot32_nvfp4_smem_swiz_rn(
    uint4 w16, float2 sc2, const void* __restrict__ smem_base_v, int hlane) {
    const uint32_t wv[4] = {w16.x, w16.y, w16.z, w16.w};
    const float sc[2] = {sc2.x, sc2.y};
    float acc = 0.f;
#if SYLPH_NVFP4_NATIVE_CVT
    const uint4* smem_base = reinterpret_cast<const uint4*>(smem_base_v);
    const int base4 = hlane << 2;
    const int mask = (hlane >> 1) & 7;
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        __half2 sub = zero_half2();
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int wi = (g << 1) + p;
            __half2 w0, w1, w2, w3;
            e2m1x8_to_f16x2x4(wv[wi], w0, w1, w2, w3);
            uint4 raw = smem_base[(base4 + wi) ^ mask];
            const __half2* x2 = reinterpret_cast<const __half2*>(&raw);
            sub = __hfma2(w0, x2[0], sub);
            sub = __hfma2(w1, x2[1], sub);
            sub = __hfma2(w2, x2[2], sub);
            sub = __hfma2(w3, x2[3], sub);
        }
        float2 sf = __half22float2(sub);
        acc = __fmaf_rn(__fadd_rn(sf.x, sf.y), sc[g], acc);
    }
    return acc;
#else
    const float4* smem_base = reinterpret_cast<const float4*>(smem_base_v);
    const int k8 = hlane << 3;
    const int mask = hlane & 7;
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        float sub0 = 0.f, sub1 = 0.f;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int wi = (g << 1) + p;
            float4 w_ev, w_od;
            e2m1x8_to_f32x4_even_odd_scaled(wv[wi], w_ev, w_od);
            const int c0 = wi << 1;
            float4 xv0 = smem_base[k8 + (c0 ^ mask)];
            float4 xv1 = smem_base[k8 + ((c0 + 1) ^ mask)];
            sub0 = __fmaf_rn(w_ev.x, xv0.x, sub0);
            sub1 = __fmaf_rn(w_od.x, xv0.y, sub1);
            sub0 = __fmaf_rn(w_ev.y, xv0.z, sub0);
            sub1 = __fmaf_rn(w_od.y, xv0.w, sub1);
            sub0 = __fmaf_rn(w_ev.z, xv1.x, sub0);
            sub1 = __fmaf_rn(w_od.z, xv1.y, sub1);
            sub0 = __fmaf_rn(w_ev.w, xv1.z, sub0);
            sub1 = __fmaf_rn(w_od.w, xv1.w, sub1);
        }
        acc = __fmaf_rn(__fadd_rn(sub0, sub1), sc[g], acc);
    }
    return acc;
#endif
}

// Dot of 32 NVFP4 weights (uint4 = 2 groups of 16, scales sc2) against linear FP32 global memory.
__device__ __forceinline__ float dot32_nvfp4_f32_rn(
    uint4 w16, float2 sc2, const float4* __restrict__ x8) {
    const uint32_t wv[4] = {w16.x, w16.y, w16.z, w16.w};
    const float sc[2] = {sc2.x, sc2.y};
    float acc = 0.f;
#if SYLPH_NVFP4_NATIVE_CVT
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        __half2 sub = zero_half2();
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int wi = (g << 1) + p;
            __half2 w0, w1, w2, w3;
            e2m1x8_to_f16x2x4(wv[wi], w0, w1, w2, w3);
            const int c0 = wi << 1;
            uint4 raw = f32x8_to_f16x8(x8[c0], x8[c0 + 1]);
            const __half2* x2 = reinterpret_cast<const __half2*>(&raw);
            sub = __hfma2(w0, x2[0], sub);
            sub = __hfma2(w1, x2[1], sub);
            sub = __hfma2(w2, x2[2], sub);
            sub = __hfma2(w3, x2[3], sub);
        }
        float2 sf = __half22float2(sub);
        acc = __fmaf_rn(__fadd_rn(sf.x, sf.y), sc[g], acc);
    }
    return acc;
#else
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        float sub0 = 0.f, sub1 = 0.f;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int wi = (g << 1) + p;
            float4 w_ev, w_od;
            e2m1x8_to_f32x4_even_odd_scaled(wv[wi], w_ev, w_od);
            const int c0 = wi << 1;
            float4 xv0 = x8[c0];
            float4 xv1 = x8[c0 + 1];
            sub0 = __fmaf_rn(w_ev.x, xv0.x, sub0);
            sub1 = __fmaf_rn(w_od.x, xv0.y, sub1);
            sub0 = __fmaf_rn(w_ev.y, xv0.z, sub0);
            sub1 = __fmaf_rn(w_od.y, xv0.w, sub1);
            sub0 = __fmaf_rn(w_ev.z, xv1.x, sub0);
            sub1 = __fmaf_rn(w_od.z, xv1.y, sub1);
            sub0 = __fmaf_rn(w_ev.w, xv1.z, sub0);
            sub1 = __fmaf_rn(w_od.w, xv1.w, sub1);
        }
        acc = __fmaf_rn(__fadd_rn(sub0, sub1), sc[g], acc);
    }
    return acc;
#endif
}

// ============================================================================
// General M-token batch kernels (used for M=1, M>16, or E!=8, and M=9 tail)
// ============================================================================
template <int H, int I, int THREADS, int W_AM, bool USE_PDL>
__global__ void moe_nvfp4_gate_up_batch(
    const bf16* __restrict__ x_all,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w1_s,
    const float* __restrict__ w1_s2,
    const int* __restrict__ eids_all,
    float* __restrict__ h_all,
    int E,
    int NE,
    bool gate_second,
    bool scales_swizzled) {
    static_assert(H == 2048, "H must be 2048");
    constexpr int NW = THREADS / 32;
    static_assert(I % NW == 0, "I must be divisible by NW");
    constexpr int W1_ROW_BYTES = H / 2;   // 1024 B/row = 32 lanes * 32 B
    constexpr int S1_ROW_BYTES = H / 16;  // 128 B/row
    constexpr int STRIDE_U4 = H / 8;      // 256 uint4 (4 KB BF16)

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

    const int row_g = gate_second ? (I + i) : i;
    const int row_u = gate_second ? i : (I + i);

    const uint8_t* w1_e = w1 + (size_t)eid * (2 * I) * W1_ROW_BYTES;
    const uint8_t* w1s_e = w1_s + (size_t)eid * (2 * I) * S1_ROW_BYTES;

    // ZERO K-LOOP: issue entire K=2048 gate & up weight + scale loads BEFORE SMEM staging!
    u32x8 gw = ldg_256_t<W_AM>(w1_e + (size_t)row_g * W1_ROW_BYTES + lane * 32);
    u32x8 uw = ldg_256_t<W_AM>(w1_e + (size_t)row_u * W1_ROW_BYTES + lane * 32);
    const uint32_t sg4_raw = load_w1_scale4(w1s_e, row_g, lane, scales_swizzled);
    const uint32_t su4_raw = load_w1_scale4(w1s_e, row_u, lane, scales_swizzled);

    __shared__ uint4 sx[STRIDE_U4];
    const bf16* x_m = x_all + (size_t)m * H;
    const int x_am = dev_align_mode(x_all);
    for (int j = tid; j < STRIDE_U4; j += THREADS) {
        sx[swiz8(j)] = stage_x_w1(ldg_nc_128_aligned(x_m + j * 8, x_am));
    }
    __syncthreads();

#if SYLPH_NVFP4_NATIVE_CVT
    float gate, up;
    dot64_nvfp4_gate_up_smem_swiz_rn(
        gw, fp8x4_to_f32x4(sg4_raw), uw, fp8x4_to_f32x4(su4_raw), sx, lane, gate, up);
#else
    float gate = dot64_nvfp4_bf16_smem_swiz_rn(gw, fp8x4_to_f32x4(sg4_raw), sx, lane);
    float up   = dot64_nvfp4_bf16_smem_swiz_rn(uw, fp8x4_to_f32x4(su4_raw), sx, lane);
#endif

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gate = __fadd_rn(gate, __shfl_down_sync(0xffffffff, gate, o));
        up   = __fadd_rn(up,   __shfl_down_sync(0xffffffff, up, o));
    }
    if (lane == 0) {
        const float s2_64 = nvfp4_global_scale(w1_s2[eid]);
        h_all[((size_t)m * E + e) * I + i] =
            silu_mul_rn(__fmul_rn(gate, s2_64), __fmul_rn(up, s2_64));
    }
    pdl_launch_dependents_t<USE_PDL>();
}

// Split-U stage1 for M=1 (and small M with E!=8): fills all 188 SMs at high occupancy!
template <int H, int I, int THREADS, int W_AM, int RPW_D, bool USE_PDL>
__global__ void moe_nvfp4_down_batch_stage1(
    const float* __restrict__ h_all,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ w2_s,
    const float* __restrict__ w2_s2,
    const int* __restrict__ eids_all,
    float* __restrict__ part_all,
    int E,
    int NE,
    bool scales_swizzled) {
    static_assert(I == 512, "I must be 512");
    constexpr int HALF_WARPS = THREADS / 16;
    static_assert(H % (HALF_WARPS * RPW_D) == 0, "H must be divisible by HALF_WARPS * RPW_D");
    constexpr int W2_ROW_BYTES = I / 2;   // 256 B/row = 16 half-warp lanes * 16 B
    constexpr int S2_ROW_BYTES = I / 16;  // 32 B/row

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
    const uint8_t* w2_e = w2 + (size_t)eid * H * W2_ROW_BYTES;
    const uint8_t* w2s_e = w2_s + (size_t)eid * H * S2_ROW_BYTES;
    const int n0 = (nt * RPW_D) * HALF_WARPS + hwid;
    uint4 w16_cur = ldg_128_t<W_AM>(w2_e + (size_t)n0 * W2_ROW_BYTES + hlane * 16);
    uint16_t s2_cur = load_w2_scale2(w2s_e, n0, hlane, scales_swizzled);
    const float global_s2_64 = (hlane == 0) ? nvfp4_global_scale(w2_s2[eid]) : 0.f;

    pdl_wait_t<USE_PDL>();

#if SYLPH_NVFP4_NATIVE_CVT
    __shared__ uint4 sh[I / 8];
    const float4* h_me4 = reinterpret_cast<const float4*>(h_all + ((size_t)m * E + e) * I);
    for (int j = tid; j < I / 8; j += THREADS) {
        sh[swiz8(j)] = f32x8_to_f16x8(__ldg(h_me4 + (j << 1)), __ldg(h_me4 + (j << 1) + 1));
    }
#else
    __shared__ float4 sh[I / 4];
    const float4* h_me4 = reinterpret_cast<const float4*>(h_all + ((size_t)m * E + e) * I);
    for (int j = tid; j < I / 4; j += THREADS) {
        sh[swiz8(j)] = __ldg(h_me4 + j);
    }
#endif
    __syncthreads();

    float* part_me = part_all + ((size_t)m * E + e) * H;
    #pragma unroll
    for (int r = 0; r < RPW_D; ++r) {
        const int n = (nt * RPW_D + r) * HALF_WARPS + hwid;
        uint4 w16_next;
        uint16_t s2_next = 0;
        if constexpr (RPW_D > 1) {
            if (r + 1 < RPW_D) {
                const int n_nxt = (nt * RPW_D + r + 1) * HALF_WARPS + hwid;
                w16_next = ldg_128_t<W_AM>(w2_e + (size_t)n_nxt * W2_ROW_BYTES + hlane * 16);
                s2_next = load_w2_scale2(w2s_e, n_nxt, hlane, scales_swizzled);
            }
        }

        float d = dot32_nvfp4_smem_swiz_rn(w16_cur, fp8x2_to_f32x2(s2_cur), sh, hlane);
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            d = __fadd_rn(d, __shfl_down_sync(0xffffffff, d, o, 16));
        }
        if (hlane == 0) part_me[n] = __fmul_rn(d, global_s2_64);

        if constexpr (RPW_D > 1) {
            if (r + 1 < RPW_D) {
                w16_cur = w16_next;
                s2_cur = s2_next;
            }
        }
    }
    pdl_launch_dependents_t<USE_PDL>();
}

// L2-hot exact slot-order 0..E-1 reduction kernel: ZERO atomics, 100% bit-exact BI!
template <int H, int E_FIXED, bool USE_PDL>
__global__ void moe_nvfp4_down_reduce(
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
__global__ void moe_nvfp4_down_batch(
    const float* __restrict__ h_all,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ w2_s,
    const float* __restrict__ w2_s2,
    const int* __restrict__ eids_all,
    const float* __restrict__ rw_all,
    bf16* __restrict__ out_all,
    int E,
    int NE,
    bool scales_swizzled) {
    constexpr int ROWS_PER_CTA = (THREADS / 32) * 2;
    constexpr int W2_ROW_BYTES = I / 2;   // 256
    constexpr int S2_ROW_BYTES = I / 16;  // 32
    const int nt = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int hlane = tid & 15;
    const int hwid = tid >> 4;
    const int n = nt * ROWS_PER_CTA + hwid;

#if SYLPH_NVFP4_NATIVE_CVT
    __shared__ uint4 sh4[MAX_E_SMEM * (I / 8)];
    const float4* h_m4 = reinterpret_cast<const float4*>(h_all + (size_t)m * E * I);
    const bool use_smem = (E <= MAX_E_SMEM);
    if (use_smem) {
        const int total_u4 = E * (I / 8);
        for (int j = tid; j < total_u4; j += THREADS) {
            sh4[swiz8(j)] = f32x8_to_f16x8(h_m4[j << 1], h_m4[(j << 1) + 1]);
        }
        __syncthreads();
    }
#else
    __shared__ float4 sh4[MAX_E_SMEM * (I / 4)];
    const float4* h_m4 = reinterpret_cast<const float4*>(h_all + (size_t)m * E * I);
    const bool use_smem = (E <= MAX_E_SMEM);
    if (use_smem) {
        const int total_f4 = E * (I / 4);
        for (int j = tid; j < total_f4; j += THREADS) sh4[swiz8(j)] = h_m4[j];
        __syncthreads();
    }
#endif
    if (n >= H) return;

    const int* eids = eids_all + (size_t)m * E;
    const float* rw = rw_all + (size_t)m * E;
    const size_t row_off = (size_t)n * W2_ROW_BYTES + hlane * 16;

    float acc = 0.f;
    int e_cur = 0;
    while (e_cur < E) {
        int cand = eids[e_cur];
        if (cand >= 0 && cand < NE) break;
        ++e_cur;
    }

    if (e_cur < E) {
        int eid_cur = eids[e_cur];
        uint4 w16_cur = ldg_128_t<W_AM>(w2 + (size_t)eid_cur * H * W2_ROW_BYTES + row_off);
        uint16_t s2_cur = load_w2_scale2(
            w2_s + (size_t)eid_cur * H * S2_ROW_BYTES, n, hlane, scales_swizzled);

        while (e_cur < E) {
            int e_next = e_cur + 1;
            int eid_next = -1;
            while (e_next < E) {
                int cand = eids[e_next];
                if (cand >= 0 && cand < NE) { eid_next = cand; break; }
                ++e_next;
            }
            uint4 w16_next;
            uint16_t s2_next = 0;
            if (eid_next >= 0) {
                w16_next = ldg_128_t<W_AM>(w2 + (size_t)eid_next * H * W2_ROW_BYTES + row_off);
                s2_next = load_w2_scale2(
                    w2_s + (size_t)eid_next * H * S2_ROW_BYTES, n, hlane, scales_swizzled);
            }

            const float2 sc2 = fp8x2_to_f32x2(s2_cur);
            float d = use_smem
#if SYLPH_NVFP4_NATIVE_CVT
                ? dot32_nvfp4_smem_swiz_rn(w16_cur, sc2, sh4 + e_cur * (I / 8), hlane)
#else
                ? dot32_nvfp4_smem_swiz_rn(w16_cur, sc2, sh4 + e_cur * (I / 4), hlane)
#endif
                : dot32_nvfp4_f32_rn(w16_cur, sc2, h_m4 + e_cur * (I / 4) + hlane * 8);

            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                d = __fadd_rn(d, __shfl_down_sync(0xffffffff, d, o, 16));
            }
            if (hlane == 0) {
                const float global_s2_64 = nvfp4_global_scale(w2_s2[eid_cur]);
                acc = __fmaf_rn(rw[e_cur], __fmul_rn(d, global_s2_64), acc);
            }

            if (eid_next < 0) break;
            e_cur = e_next;
            eid_cur = eid_next;
            w16_cur = w16_next;
            s2_cur = s2_next;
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
__global__ void moe_nvfp4_dedup_e8(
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

// Convert NVFP4->FP32 ONCE per 8-element weight word across all active tokens m!
template <int BM, int STRIDE_U4 = 256>
__device__ __forceinline__ void compute_dedup_64_nvfp4_bf16(
    const u32x8& w32, float4 sc4, const uint4* __restrict__ sx_base,
    int lane, uint32_t slots_packed, float (&acc)[BM]) {
    const float sc[4] = {sc4.x, sc4.y, sc4.z, sc4.w};
    const int k8 = lane << 3;
    const int mask = lane & 7;
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.f;

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        float sub0[BM], sub1[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) { sub0[m] = 0.f; sub1[m] = 0.f; }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int c = (g << 1) + p;
            float4 w_ev, w_od;
            e2m1x8_to_f32x4_even_odd_scaled(w32.v[c], w_ev, w_od);
            const int sidx = k8 + (c ^ mask);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (((slots_packed >> (4 * m)) & 8u) == 0u) {
                    uint4 raw = sx_base[m * STRIDE_U4 + sidx];
                    const bf162* b2 = reinterpret_cast<const bf162*>(&raw);
                    float2 f0 = __bfloat1622float2(b2[0]);
                    float2 f1 = __bfloat1622float2(b2[1]);
                    float2 f2 = __bfloat1622float2(b2[2]);
                    float2 f3 = __bfloat1622float2(b2[3]);
                    sub0[m] = __fmaf_rn(w_ev.x, f0.x, sub0[m]);
                    sub1[m] = __fmaf_rn(w_od.x, f0.y, sub1[m]);
                    sub0[m] = __fmaf_rn(w_ev.y, f1.x, sub0[m]);
                    sub1[m] = __fmaf_rn(w_od.y, f1.y, sub1[m]);
                    sub0[m] = __fmaf_rn(w_ev.z, f2.x, sub0[m]);
                    sub1[m] = __fmaf_rn(w_od.z, f2.y, sub1[m]);
                    sub0[m] = __fmaf_rn(w_ev.w, f3.x, sub0[m]);
                    sub1[m] = __fmaf_rn(w_od.w, f3.y, sub1[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (((slots_packed >> (4 * m)) & 8u) == 0u) {
                acc[m] = __fmaf_rn(__fadd_rn(sub0[m], sub1[m]), sc[g], acc[m]);
            }
        }
    }
}

template <int BM, int H, int I, int THREADS, int W_AM, int ROWS_PER_WARP = 4>
__global__ void moe_nvfp4_gate_up_dedup(
    const bf16* __restrict__ x_all,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w1_s,
    const float* __restrict__ w1_s2,
    const int* __restrict__ dedup_buf,
    float* __restrict__ h_all,
    bool gate_second,
    bool scales_swizzled) {
    static_assert(H == 2048, "H must be 2048");
    constexpr int NW = THREADS / 32;
    static_assert(I % (NW * ROWS_PER_WARP) == 0, "I must be divisible by NW * ROWS_PER_WARP");
    constexpr int W1_ROW_BYTES = H / 2;   // 1024
    constexpr int S1_ROW_BYTES = H / 16;  // 128
    constexpr int STRIDE_U4 = H / 8;      // 256 uint4 (4 KB BF16 per token -> <= 32 KB at BM=8!)

    const int it = blockIdx.x;
    const int u = blockIdx.y;
    const uint2 d = reinterpret_cast<const uint2*>(dedup_buf)[u];
    const int eid = static_cast<int>(d.x);
    if (eid < 0) return;  // unused duplicate slot -> 0 DRAM reads!
    const uint32_t slots_packed = d.y;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const uint8_t* w1_e = w1 + (size_t)eid * (2 * I) * W1_ROW_BYTES;
    const uint8_t* w1s_e = w1_s + (size_t)eid * (2 * I) * S1_ROW_BYTES;
    const float global_s2_64 = (lane == 0) ? nvfp4_global_scale(w1_s2[eid]) : 0.f;

    // Static XOR-swizzled swiz8 SMEM (<= 32 KB for ALL BM=2..8 -> 3 CTAs/SM at BM=8!).
    __shared__ uint4 sx[BM * STRIDE_U4];

    if constexpr (ROWS_PER_WARP == 1) {
        // Overlap cold-DRAM w1 gate & up loads with sx SMEM staging & __syncthreads()!
        const int i = it * NW + warp;
        const int row_g = gate_second ? (I + i) : i;
        const int row_u = gate_second ? i : (I + i);

        u32x8 gw = ldg_256_t<W_AM>(w1_e + (size_t)row_g * W1_ROW_BYTES + lane * 32);
        u32x8 uw = ldg_256_t<W_AM>(w1_e + (size_t)row_u * W1_ROW_BYTES + lane * 32);
        const uint32_t sg4_raw = load_w1_scale4(w1s_e, row_g, lane, scales_swizzled);
        const uint32_t su4_raw = load_w1_scale4(w1s_e, row_u, lane, scales_swizzled);

        const int x_am = dev_align_mode(x_all);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (((slots_packed >> (4 * m)) & 8u) == 0u) {
                uint4* sxm = sx + m * STRIDE_U4;
                const bf16* x_m = x_all + (size_t)m * H;
                for (int j = tid; j < STRIDE_U4; j += THREADS) {
                    sxm[swiz8(j)] = stage_x_w1(ldg_nc_128_aligned(x_m + j * 8, x_am));
                }
            }
        }
        __syncthreads();

#if SYLPH_NVFP4_NATIVE_CVT
        // Outer-m active-token loop: only 2 scalar + 2 half2 accumulators (<= 48 regs, 0 spills),
        // fused single-SMEM-pass gate+up with native cvt.rn.f16x2.e2m1x2 + half2 __hfma2!
        const float4 sg4 = fp8x4_to_f32x4(sg4_raw);
        const float4 su4 = fp8x4_to_f32x4(su4_raw);
        #pragma unroll 1
        for (int m = 0; m < BM; ++m) {
            const uint32_t sl = (slots_packed >> (4 * m)) & 0xFu;
            if (sl < 8u) {
                float ga, ua;
                dot64_nvfp4_gate_up_smem_swiz_rn(
                    gw, sg4, uw, su4, sx + m * STRIDE_U4, lane, ga, ua);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    ga = __fadd_rn(ga, __shfl_down_sync(0xffffffff, ga, o));
                    ua = __fadd_rn(ua, __shfl_down_sync(0xffffffff, ua, o));
                }
                if (lane == 0) {
                    h_all[((size_t)m * 8 + sl) * I + i] = silu_mul_rn(
                        __fmul_rn(ga, global_s2_64),
                        __fmul_rn(ua, global_s2_64));
                }
            }
        }
#else
        float g_acc[BM];
        compute_dedup_64_nvfp4_bf16<BM, STRIDE_U4>(
            gw, fp8x4_to_f32x4(sg4_raw), sx, lane, slots_packed, g_acc);

        float u_acc[BM];
        compute_dedup_64_nvfp4_bf16<BM, STRIDE_U4>(
            uw, fp8x4_to_f32x4(su4_raw), sx, lane, slots_packed, u_acc);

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
                    h_all[((size_t)m * 8 + sl) * I + i] = silu_mul_rn(
                        __fmul_rn(g_acc[m], global_s2_64),
                        __fmul_rn(u_acc[m], global_s2_64));
                }
            }
        }
#endif
    } else {
        // Software-pipelined 2-stage (gate / up) loop over ROWS_PER_WARP rows:
        // keeps peak weight registers low while hiding 100% of DRAM latency!
        const int i0 = (it * ROWS_PER_WARP) * NW + warp;
        const int row_g0 = gate_second ? (I + i0) : i0;
        const int row_u0 = gate_second ? i0 : (I + i0);

        u32x8 g_cur = ldg_256_t<W_AM>(w1_e + (size_t)row_g0 * W1_ROW_BYTES + lane * 32);
        u32x8 u_cur = ldg_256_t<W_AM>(w1_e + (size_t)row_u0 * W1_ROW_BYTES + lane * 32);
        uint32_t sg_cur = load_w1_scale4(w1s_e, row_g0, lane, scales_swizzled);
        uint32_t su_cur = load_w1_scale4(w1s_e, row_u0, lane, scales_swizzled);

        const int x_am = dev_align_mode(x_all);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (((slots_packed >> (4 * m)) & 8u) == 0u) {
                uint4* sxm = sx + m * STRIDE_U4;
                const bf16* x_m = x_all + (size_t)m * H;
                for (int j = tid; j < STRIDE_U4; j += THREADS) {
                    sxm[swiz8(j)] = stage_x_w1(ldg_nc_128_aligned(x_m + j * 8, x_am));
                }
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int i = (it * ROWS_PER_WARP + r) * NW + warp;
#if SYLPH_NVFP4_NATIVE_CVT
            u32x8 g_next, u_next;
            uint32_t sg_next = 0, su_next = 0;
            if (r + 1 < ROWS_PER_WARP) {
                const int i_nxt = (it * ROWS_PER_WARP + r + 1) * NW + warp;
                const int row_gn = gate_second ? (I + i_nxt) : i_nxt;
                const int row_un = gate_second ? i_nxt : (I + i_nxt);
                g_next = ldg_256_t<W_AM>(w1_e + (size_t)row_gn * W1_ROW_BYTES + lane * 32);
                u_next = ldg_256_t<W_AM>(w1_e + (size_t)row_un * W1_ROW_BYTES + lane * 32);
                sg_next = load_w1_scale4(w1s_e, row_gn, lane, scales_swizzled);
                su_next = load_w1_scale4(w1s_e, row_un, lane, scales_swizzled);
            }
            const float4 sg4 = fp8x4_to_f32x4(sg_cur);
            const float4 su4 = fp8x4_to_f32x4(su_cur);
            #pragma unroll 1
            for (int m = 0; m < BM; ++m) {
                const uint32_t sl = (slots_packed >> (4 * m)) & 0xFu;
                if (sl < 8u) {
                    float ga, ua;
                    dot64_nvfp4_gate_up_smem_swiz_rn(
                        g_cur, sg4, u_cur, su4, sx + m * STRIDE_U4, lane, ga, ua);
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        ga = __fadd_rn(ga, __shfl_down_sync(0xffffffff, ga, o));
                        ua = __fadd_rn(ua, __shfl_down_sync(0xffffffff, ua, o));
                    }
                    if (lane == 0) {
                        h_all[((size_t)m * 8 + sl) * I + i] = silu_mul_rn(
                            __fmul_rn(ga, global_s2_64),
                            __fmul_rn(ua, global_s2_64));
                    }
                }
            }
            if (r + 1 < ROWS_PER_WARP) {
                g_cur = g_next;
                sg_cur = sg_next;
                u_cur = u_next;
                su_cur = su_next;
            }
#else
            float g_acc[BM];
            compute_dedup_64_nvfp4_bf16<BM, STRIDE_U4>(
                g_cur, fp8x4_to_f32x4(sg_cur), sx, lane, slots_packed, g_acc);

            // g_cur is now dead -> immediately prefetch next row's gate while computing up!
            u32x8 g_next;
            uint32_t sg_next = 0;
            if (r + 1 < ROWS_PER_WARP) {
                const int i_nxt = (it * ROWS_PER_WARP + r + 1) * NW + warp;
                const int row_gn = gate_second ? (I + i_nxt) : i_nxt;
                g_next = ldg_256_t<W_AM>(w1_e + (size_t)row_gn * W1_ROW_BYTES + lane * 32);
                sg_next = load_w1_scale4(w1s_e, row_gn, lane, scales_swizzled);
            }

            float u_acc[BM];
            compute_dedup_64_nvfp4_bf16<BM, STRIDE_U4>(
                u_cur, fp8x4_to_f32x4(su_cur), sx, lane, slots_packed, u_acc);

            // u_cur is now dead -> immediately prefetch next row's up while reducing & storing!
            u32x8 u_next;
            uint32_t su_next = 0;
            if (r + 1 < ROWS_PER_WARP) {
                const int i_nxt = (it * ROWS_PER_WARP + r + 1) * NW + warp;
                const int row_un = gate_second ? i_nxt : (I + i_nxt);
                u_next = ldg_256_t<W_AM>(w1_e + (size_t)row_un * W1_ROW_BYTES + lane * 32);
                su_next = load_w1_scale4(w1s_e, row_un, lane, scales_swizzled);
            }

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
                        h_all[((size_t)m * 8 + sl) * I + i] = silu_mul_rn(
                            __fmul_rn(g_acc[m], global_s2_64),
                            __fmul_rn(u_acc[m], global_s2_64));
                    }
                }
            }

            if (r + 1 < ROWS_PER_WARP) {
                g_cur = g_next;
                sg_cur = sg_next;
                u_cur = u_next;
                su_cur = su_next;
            }
#endif
        }
    }
}

template <int BM, int H, int I, int THREADS, int W_AM, int RPW_D>
__global__ void moe_nvfp4_down_dedup_stage1(
    const float* __restrict__ h_all,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ w2_s,
    const float* __restrict__ w2_s2,
    const int* __restrict__ dedup_buf,
    float* __restrict__ part_all,
    bool scales_swizzled) {
    static_assert(I == 512, "I must be 512");
    constexpr int HALF_WARPS = THREADS / 16;
    static_assert(H % (HALF_WARPS * RPW_D) == 0, "H must be divisible by HALF_WARPS * RPW_D");
    constexpr int W2_ROW_BYTES = I / 2;   // 256
    constexpr int S2_ROW_BYTES = I / 16;  // 32

    const int nt = blockIdx.x;
    const int u = blockIdx.y;
    const uint2 d = reinterpret_cast<const uint2*>(dedup_buf)[u];
    const int eid = static_cast<int>(d.x);
    if (eid < 0) return;
    const uint32_t slots_packed = d.y;

    const int tid = threadIdx.x;
    const int hlane = tid & 15;
    const int hwid = tid >> 4;

    const uint8_t* w2_e = w2 + (size_t)eid * H * W2_ROW_BYTES;
    const uint8_t* w2s_e = w2_s + (size_t)eid * H * S2_ROW_BYTES;
    const float global_s2_64 = (hlane == 0) ? nvfp4_global_scale(w2_s2[eid]) : 0.f;

    // Issue r=0 DRAM weight + scale load BEFORE staging sh_u into SMEM!
    const int n0 = (nt * RPW_D) * HALF_WARPS + hwid;
    uint4 w16_cur = ldg_128_t<W_AM>(w2_e + (size_t)n0 * W2_ROW_BYTES + hlane * 16);
    uint16_t s2_cur = load_w2_scale2(w2s_e, n0, hlane, scales_swizzled);

#if SYLPH_NVFP4_NATIVE_CVT
    // Static FP16 swiz8 SMEM <= 8 KB at BM=8 (half footprint, 1x LDS.128 per 8 elements!).
    __shared__ uint4 sh_u[BM][I / 8];
    const float4* h4 = reinterpret_cast<const float4*>(h_all);
    const int grp = tid >> 6;   // 0..3 (THREADS == 256)
    const int idx = tid & 63;   // 0..63
    const int sw_idx = swiz8(idx);
    #pragma unroll
    for (int m0 = 0; m0 < BM; m0 += 4) {
        const int m = m0 + grp;
        if (m < BM) {
            const uint32_t sl = (slots_packed >> (4 * m)) & 0xFu;
            if (sl < 8u) {
                const float4* h_src = h4 + (m * 8 + sl) * (I / 4) + (idx << 1);
                sh_u[m][sw_idx] = f32x8_to_f16x8(__ldg(h_src), __ldg(h_src + 1));
            }
        }
    }
    __syncthreads();
#else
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
#endif

    #pragma unroll 1
    for (int r = 0; r < RPW_D; ++r) {
        const int n = (nt * RPW_D + r) * HALF_WARPS + hwid;
        uint4 w16_next;
        uint16_t s2_next = 0;
        if constexpr (RPW_D > 1) {
            if (r + 1 < RPW_D) {
                const int n_nxt = (nt * RPW_D + r + 1) * HALF_WARPS + hwid;
                w16_next = ldg_128_t<W_AM>(w2_e + (size_t)n_nxt * W2_ROW_BYTES + hlane * 16);
                s2_next = load_w2_scale2(w2s_e, n_nxt, hlane, scales_swizzled);
            }
        }

        const float2 sc2 = fp8x2_to_f32x2(s2_cur);
#if SYLPH_NVFP4_NATIVE_CVT
        #pragma unroll 1
        for (int m = 0; m < BM; ++m) {
            const uint32_t sl = (slots_packed >> (4 * m)) & 0xFu;
            if (sl < 8u) {
                float dval = dot32_nvfp4_smem_swiz_rn(w16_cur, sc2, sh_u[m], hlane);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    dval = __fadd_rn(dval, __shfl_down_sync(0xffffffff, dval, o, 16));
                }
                if (hlane == 0) {
                    part_all[((size_t)m * 8 + sl) * H + n] = __fmul_rn(dval, global_s2_64);
                }
            }
        }
#else
        const uint32_t wv[4] = {w16_cur.x, w16_cur.y, w16_cur.z, w16_cur.w};
        const float sc[2] = {sc2.x, sc2.y};

        // Decode NVFP4->FP32 ONCE per 8-element word across all active tokens m!
        float d_acc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) d_acc[m] = 0.f;

        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            float sub0[BM], sub1[BM];
            #pragma unroll
            for (int m = 0; m < BM; ++m) { sub0[m] = 0.f; sub1[m] = 0.f; }
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int wi = (g << 1) + p;
                float4 w_ev, w_od;
                e2m1x8_to_f32x4_even_odd_scaled(wv[wi], w_ev, w_od);
                const int c0 = wi << 1;
                const int sidx0 = k8 + (c0 ^ mask);
                const int sidx1 = k8 + ((c0 + 1) ^ mask);
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (((slots_packed >> (4 * m)) & 8u) == 0u) {
                        float4 xv0 = sh_u[m][sidx0];
                        float4 xv1 = sh_u[m][sidx1];
                        sub0[m] = __fmaf_rn(w_ev.x, xv0.x, sub0[m]);
                        sub1[m] = __fmaf_rn(w_od.x, xv0.y, sub1[m]);
                        sub0[m] = __fmaf_rn(w_ev.y, xv0.z, sub0[m]);
                        sub1[m] = __fmaf_rn(w_od.y, xv0.w, sub1[m]);
                        sub0[m] = __fmaf_rn(w_ev.z, xv1.x, sub0[m]);
                        sub1[m] = __fmaf_rn(w_od.z, xv1.y, sub1[m]);
                        sub0[m] = __fmaf_rn(w_ev.w, xv1.z, sub0[m]);
                        sub1[m] = __fmaf_rn(w_od.w, xv1.w, sub1[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (((slots_packed >> (4 * m)) & 8u) == 0u) {
                    d_acc[m] = __fmaf_rn(__fadd_rn(sub0[m], sub1[m]), sc[g], d_acc[m]);
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const uint32_t sl = (slots_packed >> (4 * m)) & 0xFu;
            if (sl < 8u) {
                float dval = d_acc[m];
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    dval = __fadd_rn(dval, __shfl_down_sync(0xffffffff, dval, o, 16));
                }
                if (hlane == 0) {
                    part_all[((size_t)m * 8 + sl) * H + n] = __fmul_rn(dval, global_s2_64);
                }
            }
        }
#endif

        if constexpr (RPW_D > 1) {
            if (r + 1 < RPW_D) {
                w16_cur = w16_next;
                s2_cur = s2_next;
            }
        }
    }
}

template <int BM, int H, int I, int T, int W_AM, int RPW>
static inline void launch_gate_up_dedup_impl(
    const bf16* x_ptr,
    const uint8_t* w1_ptr,
    const uint8_t* w1s_ptr,
    const float* w1s2_ptr,
    const int* dedup_ptr,
    float* h_ptr,
    bool gate_second,
    bool scales_swizzled,
    cudaStream_t stream) {
    constexpr int NW = T / 32;
    constexpr int MAX_U = BM * 8;
    dim3 g1((I + NW * RPW - 1) / (NW * RPW), MAX_U);
    moe_nvfp4_gate_up_dedup<BM, H, I, T, W_AM, RPW><<<g1, T, 0, stream>>>(
        x_ptr, w1_ptr, w1s_ptr, w1s2_ptr, dedup_ptr, h_ptr, gate_second, scales_swizzled);
}

template <int BM, int H, int I, int T, int RPW>
static inline void launch_gate_up_dedup_am(
    const bf16* x_ptr,
    const uint8_t* w1_ptr,
    const uint8_t* w1s_ptr,
    const float* w1s2_ptr,
    const int* dedup_ptr,
    float* h_ptr,
    bool gate_second,
    bool scales_swizzled,
    int w1_am,
    cudaStream_t stream) {
    if (w1_am == 2) {
        launch_gate_up_dedup_impl<BM, H, I, T, 2, RPW>(
            x_ptr, w1_ptr, w1s_ptr, w1s2_ptr, dedup_ptr, h_ptr, gate_second, scales_swizzled, stream);
    } else if (w1_am == 1) {
        launch_gate_up_dedup_impl<BM, H, I, T, 1, RPW>(
            x_ptr, w1_ptr, w1s_ptr, w1s2_ptr, dedup_ptr, h_ptr, gate_second, scales_swizzled, stream);
    } else {
        launch_gate_up_dedup_impl<BM, H, I, T, 0, RPW>(
            x_ptr, w1_ptr, w1s_ptr, w1s2_ptr, dedup_ptr, h_ptr, gate_second, scales_swizzled, stream);
    }
}

template <int BM, int H, int I, int T, int RPW_D>
static inline void launch_down_dedup_stage1_am(
    const float* h_ptr,
    const uint8_t* w2_ptr,
    const uint8_t* w2s_ptr,
    const float* w2s2_ptr,
    const int* dedup_ptr,
    float* part_ptr,
    bool scales_swizzled,
    int w2_am,
    cudaStream_t stream) {
    constexpr int HALF_WARPS = T / 16;
    constexpr int MAX_U = BM * 8;
    dim3 g2(H / (HALF_WARPS * RPW_D), MAX_U);
    if (w2_am >= 1) {
        moe_nvfp4_down_dedup_stage1<BM, H, I, T, 1, RPW_D><<<g2, T, 0, stream>>>(
            h_ptr, w2_ptr, w2s_ptr, w2s2_ptr, dedup_ptr, part_ptr, scales_swizzled);
    } else {
        moe_nvfp4_down_dedup_stage1<BM, H, I, T, 0, RPW_D><<<g2, T, 0, stream>>>(
            h_ptr, w2_ptr, w2s_ptr, w2s2_ptr, dedup_ptr, part_ptr, scales_swizzled);
    }
}

template <int BM, int H, int I, int T>
static void launch_nvfp4_dedup_e8(
    const bf16* x_ptr,
    const uint8_t* w1_ptr,
    const uint8_t* w1s_ptr,
    const float* w1s2_ptr,
    const uint8_t* w2_ptr,
    const uint8_t* w2s_ptr,
    const float* w2s2_ptr,
    const int* eids_ptr,
    const float* rw_ptr,
    bf16* out_ptr,
    float* h_ptr,
    float* part_ptr,
    int* dedup_ptr,
    int NE,
    bool gate_second,
    bool scales_swizzled,
    int w1_am,
    int w2_am,
    int rpw,
    cudaStream_t stream) {
    constexpr int T_DEDUP = (BM * 8 <= 32) ? 32 : 64;
    moe_nvfp4_dedup_e8<BM><<<1, T_DEDUP, 0, stream>>>(eids_ptr, dedup_ptr, NE);

    if (rpw == 1) {
        launch_gate_up_dedup_am<BM, H, I, T, 1>(
            x_ptr, w1_ptr, w1s_ptr, w1s2_ptr, dedup_ptr, h_ptr,
            gate_second, scales_swizzled, w1_am, stream);
        launch_down_dedup_stage1_am<BM, H, I, T, 2>(
            h_ptr, w2_ptr, w2s_ptr, w2s2_ptr, dedup_ptr, part_ptr,
            scales_swizzled, w2_am, stream);
    } else {
        launch_gate_up_dedup_am<BM, H, I, T, 4>(
            x_ptr, w1_ptr, w1s_ptr, w1s2_ptr, dedup_ptr, h_ptr,
            gate_second, scales_swizzled, w1_am, stream);
        launch_down_dedup_stage1_am<BM, H, I, T, 4>(
            h_ptr, w2_ptr, w2s_ptr, w2s2_ptr, dedup_ptr, part_ptr,
            scales_swizzled, w2_am, stream);
    }

    dim3 gr((H + 255) / 256, BM);
    moe_nvfp4_down_reduce<H, 8, false><<<gr, 256, 0, stream>>>(
        part_ptr, eids_ptr, rw_ptr, out_ptr, 8, NE);
}

template <int H, int I, int T, bool USE_PDL>
static void launch_nvfp4_batch_impl(
    const bf16* x_ptr,
    const uint8_t* w1_ptr,
    const uint8_t* w1s_ptr,
    const float* w1s2_ptr,
    const uint8_t* w2_ptr,
    const uint8_t* w2s_ptr,
    const float* w2s2_ptr,
    const int* eids_ptr,
    const float* rw_ptr,
    bf16* out_ptr,
    float* h_ptr,
    float* part_ptr,
    int M,
    int E,
    int NE,
    bool gate_second,
    bool scales_swizzled,
    int w1_am,
    int w2_am,
    bool use_split_down,
    cudaStream_t stream) {
    constexpr int NW = T / 32;
    constexpr int ROWS_DOWN = NW * 2;
    dim3 g1((I + NW - 1) / NW, E, M);
    if (w1_am == 2) {
        moe_nvfp4_gate_up_batch<H, I, T, 2, USE_PDL><<<g1, T, 0, stream>>>(
            x_ptr, w1_ptr, w1s_ptr, w1s2_ptr, eids_ptr, h_ptr, E, NE, gate_second, scales_swizzled);
    } else if (w1_am == 1) {
        moe_nvfp4_gate_up_batch<H, I, T, 1, USE_PDL><<<g1, T, 0, stream>>>(
            x_ptr, w1_ptr, w1s_ptr, w1s2_ptr, eids_ptr, h_ptr, E, NE, gate_second, scales_swizzled);
    } else {
        moe_nvfp4_gate_up_batch<H, I, T, 0, USE_PDL><<<g1, T, 0, stream>>>(
            x_ptr, w1_ptr, w1s_ptr, w1s2_ptr, eids_ptr, h_ptr, E, NE, gate_second, scales_swizzled);
    }

    if (use_split_down && part_ptr != nullptr) {
        constexpr int RPW_D = 2;
        constexpr int HALF_WARPS = T / 16;
        dim3 g2(H / (HALF_WARPS * RPW_D), E, M);
        if constexpr (USE_PDL) {
            if (w2_am >= 1) {
                launch_pdl(
                    moe_nvfp4_down_batch_stage1<H, I, T, 1, RPW_D, true>,
                    g2, dim3(T), 0, stream,
                    h_ptr, w2_ptr, w2s_ptr, w2s2_ptr, eids_ptr, part_ptr, E, NE, scales_swizzled);
            } else {
                launch_pdl(
                    moe_nvfp4_down_batch_stage1<H, I, T, 0, RPW_D, true>,
                    g2, dim3(T), 0, stream,
                    h_ptr, w2_ptr, w2s_ptr, w2s2_ptr, eids_ptr, part_ptr, E, NE, scales_swizzled);
            }
            dim3 gr((H + 255) / 256, M);
            if (E == 8) {
                launch_pdl(
                    moe_nvfp4_down_reduce<H, 8, true>,
                    gr, dim3(256), 0, stream,
                    part_ptr, eids_ptr, rw_ptr, out_ptr, 8, NE);
            } else {
                launch_pdl(
                    moe_nvfp4_down_reduce<H, 0, true>,
                    gr, dim3(256), 0, stream,
                    part_ptr, eids_ptr, rw_ptr, out_ptr, E, NE);
            }
        } else {
            if (w2_am >= 1) {
                moe_nvfp4_down_batch_stage1<H, I, T, 1, RPW_D, false><<<g2, T, 0, stream>>>(
                    h_ptr, w2_ptr, w2s_ptr, w2s2_ptr, eids_ptr, part_ptr, E, NE, scales_swizzled);
            } else {
                moe_nvfp4_down_batch_stage1<H, I, T, 0, RPW_D, false><<<g2, T, 0, stream>>>(
                    h_ptr, w2_ptr, w2s_ptr, w2s2_ptr, eids_ptr, part_ptr, E, NE, scales_swizzled);
            }
            dim3 gr((H + 255) / 256, M);
            if (E == 8) {
                moe_nvfp4_down_reduce<H, 8, false><<<gr, 256, 0, stream>>>(
                    part_ptr, eids_ptr, rw_ptr, out_ptr, 8, NE);
            } else {
                moe_nvfp4_down_reduce<H, 0, false><<<gr, 256, 0, stream>>>(
                    part_ptr, eids_ptr, rw_ptr, out_ptr, E, NE);
            }
        }
    } else {
        dim3 g2((H + ROWS_DOWN - 1) / ROWS_DOWN, M);
        if (w2_am >= 1) {
            moe_nvfp4_down_batch<H, I, T, 1><<<g2, T, 0, stream>>>(
                h_ptr, w2_ptr, w2s_ptr, w2s2_ptr, eids_ptr, rw_ptr, out_ptr, E, NE, scales_swizzled);
        } else {
            moe_nvfp4_down_batch<H, I, T, 0><<<g2, T, 0, stream>>>(
                h_ptr, w2_ptr, w2s_ptr, w2s2_ptr, eids_ptr, rw_ptr, out_ptr, E, NE, scales_swizzled);
        }
    }
}

template <int H, int I, int T>
static void launch_nvfp4_batch(
    const bf16* x_ptr,
    const uint8_t* w1_ptr,
    const uint8_t* w1s_ptr,
    const float* w1s2_ptr,
    const uint8_t* w2_ptr,
    const uint8_t* w2s_ptr,
    const float* w2s2_ptr,
    const int* eids_ptr,
    const float* rw_ptr,
    bf16* out_ptr,
    float* h_ptr,
    float* part_ptr,
    int M,
    int E,
    int NE,
    bool gate_second,
    bool scales_swizzled,
    int w1_am,
    int w2_am,
    bool use_split_down,
    bool use_pdl,
    cudaStream_t stream) {
    if (use_pdl && use_split_down && part_ptr != nullptr) {
        launch_nvfp4_batch_impl<H, I, T, true>(
            x_ptr, w1_ptr, w1s_ptr, w1s2_ptr, w2_ptr, w2s_ptr, w2s2_ptr,
            eids_ptr, rw_ptr, out_ptr, h_ptr, part_ptr, M, E, NE,
            gate_second, scales_swizzled, w1_am, w2_am, true, stream);
    } else {
        launch_nvfp4_batch_impl<H, I, T, false>(
            x_ptr, w1_ptr, w1s_ptr, w1s2_ptr, w2_ptr, w2s_ptr, w2s2_ptr,
            eids_ptr, rw_ptr, out_ptr, h_ptr, part_ptr, M, E, NE,
            gate_second, scales_swizzled, w1_am, w2_am, use_split_down, stream);
    }
}

template <int H, int I, int T>
static void dispatch_nvfp4_dedup_chunk_e8(
    int chunk_m,
    const bf16* x_ptr,
    const uint8_t* w1_ptr,
    const uint8_t* w1s_ptr,
    const float* w1s2_ptr,
    const uint8_t* w2_ptr,
    const uint8_t* w2s_ptr,
    const float* w2s2_ptr,
    const int* eids_ptr,
    const float* rw_ptr,
    bf16* out_ptr,
    float* h_ptr,
    float* part_ptr,
    int* dedup_ptr,
    int NE,
    bool gate_second,
    bool scales_swizzled,
    int w1_am,
    int w2_am,
    int rpw,
    bool use_pdl_m1,
    cudaStream_t stream) {
    switch (chunk_m) {
        case 1:
            launch_nvfp4_batch<H, I, T>(
                x_ptr, w1_ptr, w1s_ptr, w1s2_ptr, w2_ptr, w2s_ptr, w2s2_ptr,
                eids_ptr, rw_ptr, out_ptr, h_ptr, part_ptr, 1, 8, NE,
                gate_second, scales_swizzled, w1_am, w2_am,
                /*use_split_down=*/true, use_pdl_m1, stream);
            break;
        case 2:
            launch_nvfp4_dedup_e8<2, H, I, T>(
                x_ptr, w1_ptr, w1s_ptr, w1s2_ptr, w2_ptr, w2s_ptr, w2s2_ptr,
                eids_ptr, rw_ptr, out_ptr, h_ptr, part_ptr, dedup_ptr, NE,
                gate_second, scales_swizzled, w1_am, w2_am, rpw, stream);
            break;
        case 3:
            launch_nvfp4_dedup_e8<3, H, I, T>(
                x_ptr, w1_ptr, w1s_ptr, w1s2_ptr, w2_ptr, w2s_ptr, w2s2_ptr,
                eids_ptr, rw_ptr, out_ptr, h_ptr, part_ptr, dedup_ptr, NE,
                gate_second, scales_swizzled, w1_am, w2_am, rpw, stream);
            break;
        case 4:
            launch_nvfp4_dedup_e8<4, H, I, T>(
                x_ptr, w1_ptr, w1s_ptr, w1s2_ptr, w2_ptr, w2s_ptr, w2s2_ptr,
                eids_ptr, rw_ptr, out_ptr, h_ptr, part_ptr, dedup_ptr, NE,
                gate_second, scales_swizzled, w1_am, w2_am, rpw, stream);
            break;
        case 5:
            launch_nvfp4_dedup_e8<5, H, I, T>(
                x_ptr, w1_ptr, w1s_ptr, w1s2_ptr, w2_ptr, w2s_ptr, w2s2_ptr,
                eids_ptr, rw_ptr, out_ptr, h_ptr, part_ptr, dedup_ptr, NE,
                gate_second, scales_swizzled, w1_am, w2_am, rpw, stream);
            break;
        case 6:
            launch_nvfp4_dedup_e8<6, H, I, T>(
                x_ptr, w1_ptr, w1s_ptr, w1s2_ptr, w2_ptr, w2s_ptr, w2s2_ptr,
                eids_ptr, rw_ptr, out_ptr, h_ptr, part_ptr, dedup_ptr, NE,
                gate_second, scales_swizzled, w1_am, w2_am, rpw, stream);
            break;
        case 7:
            launch_nvfp4_dedup_e8<7, H, I, T>(
                x_ptr, w1_ptr, w1s_ptr, w1s2_ptr, w2_ptr, w2s_ptr, w2s2_ptr,
                eids_ptr, rw_ptr, out_ptr, h_ptr, part_ptr, dedup_ptr, NE,
                gate_second, scales_swizzled, w1_am, w2_am, rpw, stream);
            break;
        case 8:
            launch_nvfp4_dedup_e8<8, H, I, T>(
                x_ptr, w1_ptr, w1s_ptr, w1s2_ptr, w2_ptr, w2s_ptr, w2s2_ptr,
                eids_ptr, rw_ptr, out_ptr, h_ptr, part_ptr, dedup_ptr, NE,
                gate_second, scales_swizzled, w1_am, w2_am, rpw, stream);
            break;
        default:
            TORCH_CHECK(false, "dispatch_nvfp4_dedup_chunk_e8: chunk_m must be in [1, 8]");
    }
}

void fused_moe_nvfp4(
    torch::Tensor x,
    torch::Tensor w1,
    torch::Tensor w1_s,
    torch::Tensor w1_s2,
    torch::Tensor w2,
    torch::Tensor w2_s,
    torch::Tensor w2_s2,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor out,
    bool gate_second = true,
    bool scales_swizzled = true,
    int rows_per_warp_override = 0) {
    constexpr int H = 2048, I = 512, T = 256;
    TORCH_CHECK(x.is_cuda() && w1.is_cuda() && w1_s.is_cuda() && w1_s2.is_cuda() &&
                w2.is_cuda() && w2_s.is_cuda() && w2_s2.is_cuda() &&
                topk_ids.is_cuda() && topk_weights.is_cuda() && out.is_cuda(),
                "fused_moe_nvfp4: all tensors must be on CUDA");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16,
                "fused_moe_nvfp4: x and out must be bfloat16");
    TORCH_CHECK(w1.scalar_type() == torch::kUInt8 && w2.scalar_type() == torch::kUInt8,
                "fused_moe_nvfp4: w1 and w2 must be uint8");
    TORCH_CHECK((w1_s.scalar_type() == torch::kFloat8_e4m3fn || w1_s.scalar_type() == torch::kUInt8) &&
                (w2_s.scalar_type() == torch::kFloat8_e4m3fn || w2_s.scalar_type() == torch::kUInt8),
                "fused_moe_nvfp4: w1_s and w2_s must be float8_e4m3fn (or uint8)");
    TORCH_CHECK(w1_s2.scalar_type() == torch::kFloat32 && w2_s2.scalar_type() == torch::kFloat32,
                "fused_moe_nvfp4: w1_s2 and w2_s2 must be float32");
    TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32 && topk_weights.scalar_type() == torch::kFloat32,
                "fused_moe_nvfp4: topk_ids must be int32 and topk_weights must be float32");
    TORCH_CHECK(x.is_contiguous() && w1.is_contiguous() && w1_s.is_contiguous() && w1_s2.is_contiguous() &&
                w2.is_contiguous() && w2_s.is_contiguous() && w2_s2.is_contiguous() &&
                topk_ids.is_contiguous() && topk_weights.is_contiguous() && out.is_contiguous(),
                "fused_moe_nvfp4: all tensors must be contiguous");
    TORCH_CHECK(rows_per_warp_override == 0 || rows_per_warp_override == 1 || rows_per_warp_override == 4,
                "fused_moe_nvfp4: rows_per_warp_override must be 0 (auto), 1, or 4");

    TORCH_CHECK(x.dim() == 2 && x.size(1) == H, "fused_moe_nvfp4: x must be [M, H=2048]");
    const int M = static_cast<int>(x.size(0));
    const int E = static_cast<int>(topk_ids.size(1));
    const int NE = static_cast<int>(w1.size(0));
    TORCH_CHECK(M >= 1 && M <= 65535, "fused_moe_nvfp4: M must be in [1, 65535]");
    TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.size(0) == M,
                "fused_moe_nvfp4: topk_ids must be [M, E]");
    TORCH_CHECK(topk_weights.dim() == 2 && topk_weights.size(0) == M && topk_weights.size(1) == E,
                "fused_moe_nvfp4: topk_weights must be [M, E]");
    TORCH_CHECK(out.dim() == 2 && out.size(0) == M && out.size(1) == H,
                "fused_moe_nvfp4: out must be [M, 2048]");
    TORCH_CHECK(w1.dim() == 3 && w1.size(1) == 2 * I && w1.size(2) == H / 2,
                "fused_moe_nvfp4: w1 must be [NE, 1024, 1024]");
    TORCH_CHECK(w1_s.dim() == 3 && w1_s.size(0) == NE &&
                w1_s.size(1) == 2 * I && w1_s.size(2) == H / 16,
                "fused_moe_nvfp4: w1_s must be [NE, 1024, 128]");
    TORCH_CHECK(w1_s2.numel() == NE, "fused_moe_nvfp4: w1_s2 must have NE elements");
    TORCH_CHECK(w2.dim() == 3 && w2.size(0) == NE && w2.size(1) == H && w2.size(2) == I / 2,
                "fused_moe_nvfp4: w2 must be [NE, 2048, 256]");
    TORCH_CHECK(w2_s.dim() == 3 && w2_s.size(0) == NE &&
                w2_s.size(1) == H && w2_s.size(2) == I / 16,
                "fused_moe_nvfp4: w2_s must be [NE, 2048, 32]");
    TORCH_CHECK(w2_s2.numel() == NE, "fused_moe_nvfp4: w2_s2 must have NE elements");

    auto stream = at::cuda::getCurrentCUDAStream();
    const bf16* x_ptr = reinterpret_cast<const bf16*>(x.data_ptr());
    const uint8_t* w1_ptr = reinterpret_cast<const uint8_t*>(w1.data_ptr());
    const uint8_t* w1s_ptr = reinterpret_cast<const uint8_t*>(w1_s.data_ptr());
    const float* w1s2_ptr = w1_s2.data_ptr<float>();
    const uint8_t* w2_ptr = reinterpret_cast<const uint8_t*>(w2.data_ptr());
    const uint8_t* w2s_ptr = reinterpret_cast<const uint8_t*>(w2_s.data_ptr());
    const float* w2s2_ptr = w2_s2.data_ptr<float>();
    const int* eids_ptr = topk_ids.data_ptr<int>();
    const float* rw_ptr = topk_weights.data_ptr<float>();
    bf16* out_ptr = reinterpret_cast<bf16*>(out.data_ptr());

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
        dispatch_nvfp4_dedup_chunk_e8<H, I, T>(
            M, x_ptr, w1_ptr, w1s_ptr, w1s2_ptr, w2_ptr, w2s_ptr, w2s2_ptr,
            eids_ptr, rw_ptr, out_ptr, h_batch.data_ptr<float>(), part_batch.data_ptr<float>(),
            dedup_buf.data_ptr<int>(), NE, gate_second, scales_swizzled,
            w1_am, w2_am, rpw, use_pdl_m1, stream);
        return;
    }

    if (E == 8 && M >= 9 && M <= 16) {
        // DSpine-ready chunked 2-pass cross-token dedup: 8 + (M - 8).
        torch::Tensor h_chunk = torch::empty({8, 8, I}, x.options().dtype(torch::kFloat32));
        torch::Tensor part_chunk = torch::empty({8, 8, H}, x.options().dtype(torch::kFloat32));
        torch::Tensor dedup_buf = torch::empty({2 * 8 * 8}, x.options().dtype(torch::kInt32));
        float* h_ptr = h_chunk.data_ptr<float>();
        float* part_ptr = part_chunk.data_ptr<float>();
        int* dedup_ptr = dedup_buf.data_ptr<int>();

        dispatch_nvfp4_dedup_chunk_e8<H, I, T>(
            8, x_ptr, w1_ptr, w1s_ptr, w1s2_ptr, w2_ptr, w2s_ptr, w2s2_ptr,
            eids_ptr, rw_ptr, out_ptr, h_ptr, part_ptr, dedup_ptr, NE,
            gate_second, scales_swizzled, w1_am, w2_am, rpw, use_pdl_m1, stream);

        const int m2 = M - 8;
        dispatch_nvfp4_dedup_chunk_e8<H, I, T>(
            m2,
            x_ptr + (size_t)8 * H,
            w1_ptr, w1s_ptr, w1s2_ptr, w2_ptr, w2s_ptr, w2s2_ptr,
            eids_ptr + (size_t)8 * 8,
            rw_ptr + (size_t)8 * 8,
            out_ptr + (size_t)8 * H,
            h_ptr, part_ptr, dedup_ptr, NE,
            gate_second, scales_swizzled, w1_am, w2_am, rpw, use_pdl_m1, stream);
        return;
    }

    // General batched launch for M=1, M>16, or E!=8.
    const bool use_split_down = (M == 1) || (M <= 2 && sm_count > 64);
    torch::Tensor h_batch = torch::empty({M, E, I}, x.options().dtype(torch::kFloat32));
    torch::Tensor part_batch;
    float* part_ptr = nullptr;
    if (use_split_down) {
        part_batch = torch::empty({M, E, H}, x.options().dtype(torch::kFloat32));
        part_ptr = part_batch.data_ptr<float>();
    }
    launch_nvfp4_batch<H, I, T>(
        x_ptr, w1_ptr, w1s_ptr, w1s2_ptr, w2_ptr, w2s_ptr, w2s2_ptr,
        eids_ptr, rw_ptr, out_ptr, h_batch.data_ptr<float>(), part_ptr,
        M, E, NE, gate_second, scales_swizzled, w1_am, w2_am,
        use_split_down, use_pdl_m1, stream);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_moe_nvfp4", &fused_moe_nvfp4,
          "Fused W4A16/BF16 NVFP4 MoE SwiGLU megakernel w/ M=2..8 & M=9..16 chunked dedup (bit-exact BI, sm_120/sm_121)",
          py::arg("x"),
          py::arg("w1"), py::arg("w1_s"), py::arg("w1_s2"),
          py::arg("w2"), py::arg("w2_s"), py::arg("w2_s2"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("out"),
          py::arg("gate_second") = true,
          py::arg("scales_swizzled") = true,
          py::arg("rows_per_warp_override") = 0);
}
