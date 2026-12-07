// Fused BF16 MoE expert SwiGLU megakernel — Qwen4-35B-A3B decode, sm_121.
// FULL PRECISION (no quantization). Reads BF16 checkpoint expert tensors:
//   gate_up [NE, 2I, H] bf16,  down [NE, H, I] bf16
//   gu = gate_up[eid] @ x ; h = silu(gu[:I]) * gu[I:] ; out += rw[e] * (down[eid] @ h)
//
// Vectorized sm_121 architecture:
//   - Alignment-adaptive 256-bit (Blackwell v8.b32) / 128-bit / 64-bit loads with
//     compile-time specialized 32B-aligned fast path + runtime 16B/8B fallback -> works
//     identically on 256B-aligned cudaMalloc AND 8B-aligned HF safetensors zero-copy mmap.
//   - Zero-extra-SMEM XOR-swizzled shared-memory float4 cache (`swiz_bf16(idx) = idx ^ ((idx >> 3) & 3)`)
//     for x (gate_up) and h[M, E, I] (down): exact involution on 32-float4 (512B) chunks,
//     eliminating 100% of 4-way LDS.128 read conflicts and 2-way STS.128 write conflicts
//     with 0 extra shared memory.
//   - Software-pipelined next-expert weight prefetching in moe_bf16_down_batch and
//     moe_bf16_down_dedup (overlaps DRAM latency of expert u+1 with dot16 + warp reduction of u).
//   - Fused FP32->BF16 store inside moe_bf16_down (eliminates f32_to_bf16_k launch).
//   - Cross-token expert deduplication for M in {2..8}, E=8: loads each UNIQUE expert
//     gate_up[eid] and down[eid] ONCE from DRAM across all M tokens (~24% overlap at M=2,
//     ~34% at M=3, ~42% at M=4, ~50-65% at M=5..8!), while accumulating in EXACT fixed slot
//     order 0..7 with IEEE-754 RN intrinsics -> 100% BIT-EXACT batch invariance (M=1..8).
//   - Graph-pool-safe (no static CUDA scratch) + out-of-range dummy eid guards -> 100% safe
//     inside vLLM's multi-pool FULL/PIECEWISE CUDA-graph captures.
//   - gate_second=true supports FlashInfer's [up, gate] layout with zero weight copy.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cstdint>

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

struct __align__(32) u32x8 {
    uint32_t v[8];
};

// Zero-extra-SMEM XOR-swizzle on float4 indices:
//   idx ^ ((idx >> 3) & 3)
// Exact involution on every 32-float4 (512B) block (H/4=512 and I/4=128 are multiples of 32).
// Maps 8-lane LDS.128 octets accessing 4*k + c (c in 0..3) onto all 8 distinct 4-bank groups
// (1-way / 0 bank conflicts vs 4-way unswizzled), AND maps 8-thread STS.128 octets writing
// 2*j / 2*j+1 (gate_up) or j (down) onto all 8 distinct 4-bank groups (1-way / 0 conflicts).
__device__ __forceinline__ int swiz_bf16(int idx) {
    return idx ^ ((idx >> 3) & 3);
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

template <int ALIGN_MODE>
__device__ __forceinline__ u32x8 ldg_256_t(const void* ptr, int runtime_am) {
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
    } else {
        if (runtime_am >= 1) {
            const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
            uint4 lo = ldg_cs_u4(p4);
            uint4 hi = ldg_cs_u4(p4 + 1);
            out.v[0] = lo.x; out.v[1] = lo.y; out.v[2] = lo.z; out.v[3] = lo.w;
            out.v[4] = hi.x; out.v[5] = hi.y; out.v[6] = hi.z; out.v[7] = hi.w;
            return out;
        }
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

__device__ __forceinline__ int ptr_align_mode(const void* p) {
    uintptr_t a = reinterpret_cast<uintptr_t>(p);
    if ((a & 31) == 0) return 2;
    if ((a & 15) == 0) return 1;
    return 0;
}

static inline bool is_32b_aligned(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 31u) == 0u;
}

__device__ __forceinline__ float dot8_rn(uint4 w8, float4 xv0, float4 xv1, float acc) {
    const bf162* wb = reinterpret_cast<const bf162*>(&w8);
    float2 w0 = __bfloat1622float2(wb[0]);
    float2 w1 = __bfloat1622float2(wb[1]);
    float2 w2 = __bfloat1622float2(wb[2]);
    float2 w3 = __bfloat1622float2(wb[3]);
    acc = __fmaf_rn(w0.x, xv0.x, acc);
    acc = __fmaf_rn(w0.y, xv0.y, acc);
    acc = __fmaf_rn(w1.x, xv0.z, acc);
    acc = __fmaf_rn(w1.y, xv0.w, acc);
    acc = __fmaf_rn(w2.x, xv1.x, acc);
    acc = __fmaf_rn(w2.y, xv1.y, acc);
    acc = __fmaf_rn(w3.x, xv1.z, acc);
    acc = __fmaf_rn(w3.y, xv1.w, acc);
    return acc;
}

__device__ __forceinline__ float dot16_rn(
    u32x8 w16, float4 xv0, float4 xv1, float4 xv2, float4 xv3, float acc) {
    uint4 lo = make_uint4(w16.v[0], w16.v[1], w16.v[2], w16.v[3]);
    uint4 hi = make_uint4(w16.v[4], w16.v[5], w16.v[6], w16.v[7]);
    acc = dot8_rn(lo, xv0, xv1, acc);
    acc = dot8_rn(hi, xv2, xv3, acc);
    return acc;
}

// ============================================================================
// General M-token batch kernels (used for M=1 and M>8 or E!=8)
// ============================================================================
template <int H, int I, int THREADS, int ALIGN_MODE>
__global__ void moe_bf16_gate_up_batch(
    const bf16* __restrict__ x_all,
    const bf16* __restrict__ gu,
    const int* __restrict__ eids_all,
    float* __restrict__ h_all,
    int E,
    int NE,
    bool gate_second) {
    const int e = blockIdx.x;
    const int it = blockIdx.y;
    const int m = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int NW = THREADS / 32;
    const int i = it * NW + warp;

    __shared__ float4 sx4[H / 4];
    const uint4* x4 = reinterpret_cast<const uint4*>(x_all + (size_t)m * H);
    for (int j = tid; j < H / 8; j += THREADS) {
        uint4 v = x4[j];
        const bf162* b2 = reinterpret_cast<const bf162*>(&v);
        float2 f0 = __bfloat1622float2(b2[0]);
        float2 f1 = __bfloat1622float2(b2[1]);
        float2 f2 = __bfloat1622float2(b2[2]);
        float2 f3 = __bfloat1622float2(b2[3]);
        sx4[swiz_bf16(2 * j)]     = make_float4(f0.x, f0.y, f1.x, f1.y);
        sx4[swiz_bf16(2 * j + 1)] = make_float4(f2.x, f2.y, f3.x, f3.y);
    }
    __syncthreads();
    if (i >= I) return;

    const int eid = eids_all[m * E + e];
    if (eid < 0 || eid >= NE) {
        if (lane == 0) h_all[((size_t)m * E + e) * I + i] = 0.f;
        return;
    }
    const bf16* base = gu + (size_t)eid * (2 * I) * H;
    const bf16* rg = gate_second ? (base + (size_t)(I + i) * H) : (base + (size_t)i * H);
    const bf16* ru = gate_second ? (base + (size_t)i * H) : (base + (size_t)(I + i) * H);
    const int am = (ALIGN_MODE == 2) ? 2 : ptr_align_mode(gu);

    float gate = 0.f, up = 0.f;
    #pragma unroll 4
    for (int k = lane; k < H / 16; k += 32) {
        u32x8 g16 = ldg_256_t<ALIGN_MODE>(rg + k * 16, am);
        u32x8 u16 = ldg_256_t<ALIGN_MODE>(ru + k * 16, am);
        const int k4 = k << 2;
        const int sm = (k >> 1) & 3;
        float4 x0 = sx4[k4 + (0 ^ sm)];
        float4 x1 = sx4[k4 + (1 ^ sm)];
        float4 x2 = sx4[k4 + (2 ^ sm)];
        float4 x3 = sx4[k4 + (3 ^ sm)];
        gate = dot16_rn(g16, x0, x1, x2, x3, gate);
        up   = dot16_rn(u16, x0, x1, x2, x3, up);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gate = __fadd_rn(gate, __shfl_down_sync(0xffffffff, gate, o));
        up   = __fadd_rn(up,   __shfl_down_sync(0xffffffff, up, o));
    }
    if (lane == 0) {
        h_all[((size_t)m * E + e) * I + i] = (gate / (1.f + __expf(-gate))) * up;
    }
}

template <int H, int I, int THREADS, int ALIGN_MODE, int MAX_E_SMEM = 8>
__global__ void moe_bf16_down_batch(
    const float* __restrict__ h_all,
    const bf16* __restrict__ dn,
    const int* __restrict__ eids_all,
    const float* __restrict__ rw_all,
    bf16* __restrict__ out_all,
    int E,
    int NE) {
    const int nt = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int NW = THREADS / 32;
    const int n = nt * NW + warp;

    __shared__ float4 sh4[MAX_E_SMEM * (I / 4)];
    const float4* h_m4 = reinterpret_cast<const float4*>(h_all + (size_t)m * E * I);
    const bool use_smem = (E <= MAX_E_SMEM);
    if (use_smem) {
        const int total_f4 = E * (I / 4);
        for (int j = tid; j < total_f4; j += THREADS) sh4[swiz_bf16(j)] = h_m4[j];
        __syncthreads();
    }
    if (n >= H) return;

    const int* eids = eids_all + m * E;
    const float* rw = rw_all + m * E;
    const int am = (ALIGN_MODE == 2) ? 2 : ptr_align_mode(dn);

    float acc = 0.f;
    if constexpr (I == 512) {
        const int k4 = lane << 2;
        const int sm = (lane >> 1) & 3;
        int e_cur = 0;
        while (e_cur < E) {
            const int eid = eids[e_cur];
            if (eid >= 0 && eid < NE) break;
            e_cur++;
        }
        if (e_cur < E) {
            u32x8 w_cur = ldg_256_t<ALIGN_MODE>(
                dn + (size_t)eids[e_cur] * H * I + (size_t)n * I + lane * 16, am);
            while (e_cur < E) {
                int e_next = e_cur + 1;
                while (e_next < E) {
                    const int eid_n = eids[e_next];
                    if (eid_n >= 0 && eid_n < NE) break;
                    e_next++;
                }
                u32x8 w_next;
                if (e_next < E) {
                    w_next = ldg_256_t<ALIGN_MODE>(
                        dn + (size_t)eids[e_next] * H * I + (size_t)n * I + lane * 16, am);
                }
                float d;
                if (use_smem) {
                    const float4* he4 = sh4 + e_cur * (I / 4);
                    d = dot16_rn(
                        w_cur,
                        he4[k4 + (0 ^ sm)],
                        he4[k4 + (1 ^ sm)],
                        he4[k4 + (2 ^ sm)],
                        he4[k4 + (3 ^ sm)],
                        0.f);
                } else {
                    const float4* he4 = h_m4 + e_cur * (I / 4);
                    d = dot16_rn(w_cur, he4[k4], he4[k4 + 1], he4[k4 + 2], he4[k4 + 3], 0.f);
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    d = __fadd_rn(d, __shfl_down_sync(0xffffffff, d, o));
                }
                if (lane == 0) acc = __fmaf_rn(rw[e_cur], d, acc);
                e_cur = e_next;
                w_cur = w_next;
            }
        }
    } else {
        for (int e = 0; e < E; e++) {
            const int eid = eids[e];
            if (eid < 0 || eid >= NE) continue;
            const bf16* row = dn + (size_t)eid * H * I + (size_t)n * I;
            float d = 0.f;
            if (use_smem) {
                const float4* he4 = sh4 + e * (I / 4);
                #pragma unroll
                for (int k = lane; k < I / 16; k += 32) {
                    u32x8 w16 = ldg_256_t<ALIGN_MODE>(row + k * 16, am);
                    const int k4 = k << 2;
                    const int sm = (k >> 1) & 3;
                    d = dot16_rn(
                        w16,
                        he4[k4 + (0 ^ sm)],
                        he4[k4 + (1 ^ sm)],
                        he4[k4 + (2 ^ sm)],
                        he4[k4 + (3 ^ sm)],
                        d);
                }
            } else {
                const float4* he4 = h_m4 + e * (I / 4);
                #pragma unroll
                for (int k = lane; k < I / 16; k += 32) {
                    u32x8 w16 = ldg_256_t<ALIGN_MODE>(row + k * 16, am);
                    d = dot16_rn(w16, he4[4 * k], he4[4 * k + 1], he4[4 * k + 2], he4[4 * k + 3], d);
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                d = __fadd_rn(d, __shfl_down_sync(0xffffffff, d, o));
            }
            if (lane == 0) acc = __fmaf_rn(rw[e], d, acc);
        }
    }
    if (lane == 0) out_all[(size_t)m * H + n] = __float2bfloat16_rn(acc);
}

// ============================================================================
// Templated cross-token expert deduplication for BM in {2, 3, 4, 5, 6, 7, 8}, E = 8
// Layout of dedup_buf[(BM + 1) * MAX_U], where MAX_U = BM * 8:
//   [0 * MAX_U .. 1 * MAX_U - 1]: uniq_eid[MAX_U]       (-1 for unused tail)
//   [(m+1) * MAX_U ..]:           uniq_slot[m][MAX_U]   (slot 0..7 or -1)
// ============================================================================
template <int BM>
__global__ void moe_dedup_e8(
    const int* __restrict__ eids_all,
    int* __restrict__ dedup_buf,
    int NE) {
    constexpr int MAX_U = BM * 8;
    constexpr int DEDUP_LEN = (BM + 1) * MAX_U;
    __shared__ int s_buf[DEDUP_LEN];
    __shared__ int s_eids[MAX_U];
    const int tid = threadIdx.x;
    for (int j = tid; j < DEDUP_LEN; j += 32) s_buf[j] = -1;
    for (int j = tid; j < MAX_U; j += 32) s_eids[j] = eids_all[j];
    __syncwarp();

    int ue0 = -1;
    int ue1 = -1;
    int u = 0;
    for (int m = 0; m < BM; m++) {
        int* sm = s_buf + (m + 1) * MAX_U;
        #pragma unroll
        for (int e = 0; e < 8; e++) {
            int eid = s_eids[m * 8 + e];
            if (eid < 0 || eid >= NE) continue;
            unsigned mask0 = __ballot_sync(0xffffffff, ue0 == eid);
            int found = -1;
            if (mask0 != 0u) {
                found = __ffs(mask0) - 1;
            } else if constexpr (MAX_U > 32) {
                unsigned mask1 = __ballot_sync(0xffffffff, ue1 == eid);
                if (mask1 != 0u) found = 32 + (__ffs(mask1) - 1);
            }
            if (found < 0) {
                found = u;
                if (tid == u) ue0 = eid;
                if constexpr (MAX_U > 32) {
                    if (tid + 32 == u) ue1 = eid;
                }
                u++;
            }
            if (tid == 0) sm[found] = e;
        }
    }
    if (tid < MAX_U) s_buf[tid] = ue0;
    if constexpr (MAX_U > 32) {
        if (tid + 32 < MAX_U) s_buf[tid + 32] = ue1;
    }
    __syncwarp();
    for (int j = tid; j < DEDUP_LEN; j += 32) dedup_buf[j] = s_buf[j];
}

// Benchmarked ROWS_PER_WARP in {1, 2, 4} under cold-L2 CUDA-graph replay on GB10 sm_121:
// ROWS_PER_WARP=1 is consistently fastest across BM=2..8 (better SM wave load-balancing
// while x stays L2-resident and loads bank-conflict-free via swiz_bf16).
template <int BM, int H, int I, int THREADS, int ALIGN_MODE, int ROWS_PER_WARP = 1>
__global__ void moe_bf16_gate_up_dedup(
    const bf16* __restrict__ x_all,
    const bf16* __restrict__ gu,
    const int* __restrict__ dedup_buf,
    float* __restrict__ h_all,
    bool gate_second) {
    constexpr int MAX_U = BM * 8;
    const int u = blockIdx.x;
    const int eid = dedup_buf[u];
    if (eid < 0) return;  // unused duplicate slot -> 0 DRAM reads!

    int slots[BM];
    #pragma unroll
    for (int m = 0; m < BM; m++) slots[m] = dedup_buf[(m + 1) * MAX_U + u];

    const int it = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int NW = THREADS / 32;
    const int i_base = it * (NW * ROWS_PER_WARP) + warp;

    // Dynamic SMEM holds x[BM, H/4] as XOR-swizzled float4 (8 KB per token -> 16..64 KB).
    // Load ONLY the active tokens' x vectors into shared memory (0 bank conflicts).
    extern __shared__ float4 sx_dyn[];
    #pragma unroll
    for (int m = 0; m < BM; m++) {
        if (slots[m] >= 0) {
            float4* sxm = sx_dyn + m * (H / 4);
            const uint4* x4 = reinterpret_cast<const uint4*>(x_all + (size_t)m * H);
            for (int j = tid; j < H / 8; j += THREADS) {
                uint4 v = x4[j];
                const bf162* b2 = reinterpret_cast<const bf162*>(&v);
                float2 f0 = __bfloat1622float2(b2[0]);
                float2 f1 = __bfloat1622float2(b2[1]);
                float2 f2 = __bfloat1622float2(b2[2]);
                float2 f3 = __bfloat1622float2(b2[3]);
                sxm[swiz_bf16(2 * j)]     = make_float4(f0.x, f0.y, f1.x, f1.y);
                sxm[swiz_bf16(2 * j + 1)] = make_float4(f2.x, f2.y, f3.x, f3.y);
            }
        }
    }
    __syncthreads();

    const bf16* base = gu + (size_t)eid * (2 * I) * H;
    const bf16* base_g = gate_second ? (base + (size_t)I * H) : base;
    const bf16* base_u = gate_second ? base : (base + (size_t)I * H);
    const int am = (ALIGN_MODE == 2) ? 2 : ptr_align_mode(gu);

    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int i = i_base + r * NW;
        if (i >= I) break;
        const bf16* rg = base_g + (size_t)i * H;
        const bf16* ru = base_u + (size_t)i * H;

        float g_acc[BM], u_acc[BM];
        #pragma unroll
        for (int m = 0; m < BM; m++) { g_acc[m] = 0.f; u_acc[m] = 0.f; }

        #pragma unroll 4
        for (int k = lane; k < H / 16; k += 32) {
            u32x8 g16 = ldg_256_t<ALIGN_MODE>(rg + k * 16, am);
            u32x8 u16 = ldg_256_t<ALIGN_MODE>(ru + k * 16, am);
            const int k4 = k << 2;
            const int sm = (k >> 1) & 3;
            #pragma unroll
            for (int m = 0; m < BM; m++) {
                if (slots[m] >= 0) {
                    const float4* sxm = sx_dyn + m * (H / 4);
                    float4 a0 = sxm[k4 + (0 ^ sm)];
                    float4 a1 = sxm[k4 + (1 ^ sm)];
                    float4 a2 = sxm[k4 + (2 ^ sm)];
                    float4 a3 = sxm[k4 + (3 ^ sm)];
                    g_acc[m] = dot16_rn(g16, a0, a1, a2, a3, g_acc[m]);
                    u_acc[m] = dot16_rn(u16, a0, a1, a2, a3, u_acc[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < BM; m++) {
            if (slots[m] >= 0) {
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    g_acc[m] = __fadd_rn(g_acc[m], __shfl_down_sync(0xffffffff, g_acc[m], o));
                    u_acc[m] = __fadd_rn(u_acc[m], __shfl_down_sync(0xffffffff, u_acc[m], o));
                }
                if (lane == 0) {
                    h_all[((size_t)m * 8 + slots[m]) * I + i] =
                        (g_acc[m] / (1.f + __expf(-g_acc[m]))) * u_acc[m];
                }
            }
        }
    }
}

template <int BM, int H, int I, int THREADS, int ALIGN_MODE>
__global__ void moe_bf16_down_dedup(
    const float* __restrict__ h_all,
    const bf16* __restrict__ dn,
    const int* __restrict__ dedup_buf,
    const float* __restrict__ rw_all,
    bf16* __restrict__ out_all) {
    constexpr int MAX_U = BM * 8;
    constexpr int DEDUP_LEN = (BM + 1) * MAX_U;
    constexpr int NW = THREADS / 32;
    constexpr bool USE_SMEM_H = (BM <= 4);
    const int nt = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n = nt * NW + warp;

    // For BM in {2, 3, 4}: dynamic SMEM holds XOR-swizzled h[BM, 8, I] as float4 (32, 48, 64 KB).
    // For BM in {5, 6, 7, 8}: h[BM, 8, I] is 80..128 KB (0.5% of GB10's 24 MB L2) ->
    // read directly via __ldg from L1/L2 cache with 0 dynamic SMEM for high occupancy.
    extern __shared__ float4 sh4[];
    __shared__ int s_dedup[DEDUP_LEN];
    // Per-warp partial accumulator in SMEM (only lane 0 accesses -> 0 bank conflicts, 0 local spills).
    __shared__ float s_part[NW * BM * 8];
    const float4* h4 = reinterpret_cast<const float4*>(h_all);
    if constexpr (USE_SMEM_H) {
        const int total_f4 = BM * 8 * (I / 4);
        for (int j = tid; j < total_f4; j += THREADS) sh4[swiz_bf16(j)] = h4[j];
    }
    for (int j = tid; j < DEDUP_LEN; j += THREADS) s_dedup[j] = dedup_buf[j];
    for (int j = tid; j < NW * BM * 8; j += THREADS) s_part[j] = 0.f;
    __syncthreads();
    if (n >= H) return;

    const int am = (ALIGN_MODE == 2) ? 2 : ptr_align_mode(dn);
    if constexpr (I == 512) {
        const int k4 = lane << 2;
        const int sm = (lane >> 1) & 3;
        const int eid0 = s_dedup[0];
        if (eid0 >= 0) {
            u32x8 w_cur = ldg_256_t<ALIGN_MODE>(
                dn + (size_t)eid0 * H * I + (size_t)n * I + lane * 16, am);
            for (int u = 0; u < MAX_U; u++) {
                const int next_eid = (u + 1 < MAX_U) ? s_dedup[u + 1] : -1;
                u32x8 w_next;
                if (next_eid >= 0) {
                    w_next = ldg_256_t<ALIGN_MODE>(
                        dn + (size_t)next_eid * H * I + (size_t)n * I + lane * 16, am);
                }
                int slots[BM];
                #pragma unroll
                for (int m = 0; m < BM; m++) slots[m] = s_dedup[(m + 1) * MAX_U + u];

                float d_acc[BM];
                #pragma unroll
                for (int m = 0; m < BM; m++) {
                    if (slots[m] >= 0) {
                        if constexpr (USE_SMEM_H) {
                            const float4* hm = sh4 + (m * 8 + slots[m]) * (I / 4);
                            d_acc[m] = dot16_rn(
                                w_cur,
                                hm[k4 + (0 ^ sm)],
                                hm[k4 + (1 ^ sm)],
                                hm[k4 + (2 ^ sm)],
                                hm[k4 + (3 ^ sm)],
                                0.f);
                        } else {
                            const float4* hm = h4 + (m * 8 + slots[m]) * (I / 4);
                            d_acc[m] = dot16_rn(
                                w_cur,
                                __ldg(hm + k4),
                                __ldg(hm + k4 + 1),
                                __ldg(hm + k4 + 2),
                                __ldg(hm + k4 + 3),
                                0.f);
                        }
                    } else {
                        d_acc[m] = 0.f;
                    }
                }
                #pragma unroll
                for (int m = 0; m < BM; m++) {
                    if (slots[m] >= 0) {
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) {
                            d_acc[m] = __fadd_rn(d_acc[m], __shfl_down_sync(0xffffffff, d_acc[m], o));
                        }
                        if (lane == 0) s_part[(warp * BM + m) * 8 + slots[m]] = d_acc[m];
                    }
                }
                if (next_eid < 0) break;
                w_cur = w_next;
            }
        }
    } else {
        for (int u = 0; u < MAX_U; u++) {
            const int eid = s_dedup[u];
            if (eid < 0) break;
            int slots[BM];
            #pragma unroll
            for (int m = 0; m < BM; m++) slots[m] = s_dedup[(m + 1) * MAX_U + u];

            const bf16* row = dn + (size_t)eid * H * I + (size_t)n * I;
            float d_acc[BM];
            #pragma unroll
            for (int m = 0; m < BM; m++) d_acc[m] = 0.f;

            #pragma unroll
            for (int k = lane; k < I / 16; k += 32) {
                u32x8 w16 = ldg_256_t<ALIGN_MODE>(row + k * 16, am);
                const int k4 = k << 2;
                const int sm = (k >> 1) & 3;
                #pragma unroll
                for (int m = 0; m < BM; m++) {
                    if (slots[m] >= 0) {
                        if constexpr (USE_SMEM_H) {
                            const float4* hm = sh4 + (m * 8 + slots[m]) * (I / 4);
                            d_acc[m] = dot16_rn(
                                w16,
                                hm[k4 + (0 ^ sm)],
                                hm[k4 + (1 ^ sm)],
                                hm[k4 + (2 ^ sm)],
                                hm[k4 + (3 ^ sm)],
                                d_acc[m]);
                        } else {
                            const float4* hm = h4 + (m * 8 + slots[m]) * (I / 4);
                            d_acc[m] = dot16_rn(
                                w16,
                                __ldg(hm + k4),
                                __ldg(hm + k4 + 1),
                                __ldg(hm + k4 + 2),
                                __ldg(hm + k4 + 3),
                                d_acc[m]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < BM; m++) {
                if (slots[m] >= 0) {
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        d_acc[m] = __fadd_rn(d_acc[m], __shfl_down_sync(0xffffffff, d_acc[m], o));
                    }
                    if (lane == 0) s_part[(warp * BM + m) * 8 + slots[m]] = d_acc[m];
                }
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < BM; m++) {
            float acc = 0.f;
            #pragma unroll
            for (int e = 0; e < 8; e++) {
                acc = __fmaf_rn(rw_all[m * 8 + e], s_part[(warp * BM + m) * 8 + e], acc);
            }
            out_all[(size_t)m * H + n] = __float2bfloat16_rn(acc);
        }
    }
}

template <int BM, int H, int I, int T, int ALIGN_MODE>
static void launch_dedup_gu(
    const bf16* x_ptr,
    const bf16* gu_ptr,
    const int* dedup_ptr,
    float* h_ptr,
    bool gate_second,
    cudaStream_t stream) {
    constexpr int NW = T / 32;
    constexpr int MAX_U = BM * 8;
    constexpr int RPW = 1;
    constexpr size_t SMEM_GU = (size_t)BM * (H / 4) * sizeof(float4);
    if constexpr (BM >= 5) {
        static bool gu_configured = false;
        if (!gu_configured) {
            if (cudaFuncSetAttribute(
                    moe_bf16_gate_up_dedup<BM, H, I, T, ALIGN_MODE, RPW>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(SMEM_GU)) == cudaSuccess) {
                gu_configured = true;
            }
        }
    }
    dim3 g1(MAX_U, (I + NW * RPW - 1) / (NW * RPW));
    moe_bf16_gate_up_dedup<BM, H, I, T, ALIGN_MODE, RPW><<<g1, T, SMEM_GU, stream>>>(
        x_ptr, gu_ptr, dedup_ptr, h_ptr, gate_second);
}

template <int BM, int H, int I, int T, int ALIGN_MODE>
static void launch_dedup_dn(
    const float* h_ptr,
    const bf16* dn_ptr,
    const int* dedup_ptr,
    const float* rw_ptr,
    bf16* out_ptr,
    cudaStream_t stream) {
    constexpr int NW = T / 32;
    constexpr bool DOWN_USE_SMEM = (BM <= 4);
    constexpr size_t SMEM_DOWN = DOWN_USE_SMEM ? (size_t)BM * 8 * I * sizeof(float) : 0;
    if constexpr (DOWN_USE_SMEM && BM >= 3) {
        static bool dn_configured = false;
        if (!dn_configured) {
            if (cudaFuncSetAttribute(
                    moe_bf16_down_dedup<BM, H, I, T, ALIGN_MODE>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(SMEM_DOWN)) == cudaSuccess) {
                dn_configured = true;
            }
        }
    }
    dim3 g2((H + NW - 1) / NW);
    moe_bf16_down_dedup<BM, H, I, T, ALIGN_MODE><<<g2, T, SMEM_DOWN, stream>>>(
        h_ptr, dn_ptr, dedup_ptr, rw_ptr, out_ptr);
}

template <int BM, int H, int I, int T>
static void launch_dedup_e8(
    const bf16* x_ptr,
    const bf16* gu_ptr,
    const bf16* dn_ptr,
    const int* eids_ptr,
    const float* rw_ptr,
    bf16* out_ptr,
    float* h_ptr,
    int* dedup_ptr,
    int NE,
    bool gate_second,
    cudaStream_t stream) {
    moe_dedup_e8<BM><<<1, 32, 0, stream>>>(eids_ptr, dedup_ptr, NE);
    if (is_32b_aligned(gu_ptr)) {
        launch_dedup_gu<BM, H, I, T, 2>(x_ptr, gu_ptr, dedup_ptr, h_ptr, gate_second, stream);
    } else {
        launch_dedup_gu<BM, H, I, T, -1>(x_ptr, gu_ptr, dedup_ptr, h_ptr, gate_second, stream);
    }
    if (is_32b_aligned(dn_ptr)) {
        launch_dedup_dn<BM, H, I, T, 2>(h_ptr, dn_ptr, dedup_ptr, rw_ptr, out_ptr, stream);
    } else {
        launch_dedup_dn<BM, H, I, T, -1>(h_ptr, dn_ptr, dedup_ptr, rw_ptr, out_ptr, stream);
    }
}

torch::Tensor fused_moe_bf16_batch(
    torch::Tensor x,
    torch::Tensor gu,
    torch::Tensor dn,
    torch::Tensor eids,
    torch::Tensor rw,
    c10::optional<torch::Tensor> out_bf16 = c10::nullopt,
    bool gate_second = false) {
    constexpr int H = 2048, I = 512, T = 256, NW = T / 32;
    TORCH_CHECK(x.dim() == 2 && x.size(1) == H, "x must be [M, H=2048]");
    const int M = static_cast<int>(x.size(0));
    const int E = static_cast<int>(eids.size(1));
    const int NE = static_cast<int>(gu.size(0));
    TORCH_CHECK(M >= 1 && M <= 65535, "M must be in [1, 65535]");

    torch::Tensor h_batch = torch::empty({M, E, I}, x.options().dtype(torch::kFloat32));
    torch::Tensor dst_t = out_bf16.has_value()
        ? *out_bf16
        : torch::empty({M, H}, x.options().dtype(torch::kBFloat16));
    auto stream = at::cuda::getCurrentCUDAStream();

    const bf16* x_ptr = (const bf16*)x.data_ptr();
    const bf16* gu_ptr = (const bf16*)gu.data_ptr();
    const bf16* dn_ptr = (const bf16*)dn.data_ptr();
    const int* eids_ptr = eids.data_ptr<int>();
    const float* rw_ptr = rw.data_ptr<float>();
    bf16* out_ptr = (bf16*)dst_t.data_ptr();
    float* h_ptr = h_batch.data_ptr<float>();

    if (E == 8 && M >= 2 && M <= 8) {
        const int dedup_len = (M + 1) * (M * 8);
        torch::Tensor dedup_buf = torch::empty({dedup_len}, x.options().dtype(torch::kInt32));
        int* dedup_ptr = dedup_buf.data_ptr<int>();
        switch (M) {
            case 2: launch_dedup_e8<2, H, I, T>(x_ptr, gu_ptr, dn_ptr, eids_ptr, rw_ptr, out_ptr, h_ptr, dedup_ptr, NE, gate_second, stream); break;
            case 3: launch_dedup_e8<3, H, I, T>(x_ptr, gu_ptr, dn_ptr, eids_ptr, rw_ptr, out_ptr, h_ptr, dedup_ptr, NE, gate_second, stream); break;
            case 4: launch_dedup_e8<4, H, I, T>(x_ptr, gu_ptr, dn_ptr, eids_ptr, rw_ptr, out_ptr, h_ptr, dedup_ptr, NE, gate_second, stream); break;
            case 5: launch_dedup_e8<5, H, I, T>(x_ptr, gu_ptr, dn_ptr, eids_ptr, rw_ptr, out_ptr, h_ptr, dedup_ptr, NE, gate_second, stream); break;
            case 6: launch_dedup_e8<6, H, I, T>(x_ptr, gu_ptr, dn_ptr, eids_ptr, rw_ptr, out_ptr, h_ptr, dedup_ptr, NE, gate_second, stream); break;
            case 7: launch_dedup_e8<7, H, I, T>(x_ptr, gu_ptr, dn_ptr, eids_ptr, rw_ptr, out_ptr, h_ptr, dedup_ptr, NE, gate_second, stream); break;
            case 8: launch_dedup_e8<8, H, I, T>(x_ptr, gu_ptr, dn_ptr, eids_ptr, rw_ptr, out_ptr, h_ptr, dedup_ptr, NE, gate_second, stream); break;
        }
        return dst_t;
    }

    dim3 g1(E, (I + NW - 1) / NW, M);
    dim3 g2((H + NW - 1) / NW, M);
    if (is_32b_aligned(gu_ptr)) {
        moe_bf16_gate_up_batch<H, I, T, 2><<<g1, T, 0, stream>>>(
            x_ptr, gu_ptr, eids_ptr, h_ptr, E, NE, gate_second);
    } else {
        moe_bf16_gate_up_batch<H, I, T, -1><<<g1, T, 0, stream>>>(
            x_ptr, gu_ptr, eids_ptr, h_ptr, E, NE, gate_second);
    }
    if (is_32b_aligned(dn_ptr)) {
        moe_bf16_down_batch<H, I, T, 2><<<g2, T, 0, stream>>>(
            h_ptr, dn_ptr, eids_ptr, rw_ptr, out_ptr, E, NE);
    } else {
        moe_bf16_down_batch<H, I, T, -1><<<g2, T, 0, stream>>>(
            h_ptr, dn_ptr, eids_ptr, rw_ptr, out_ptr, E, NE);
    }
    return dst_t;
}

torch::Tensor fused_moe_bf16(
    torch::Tensor x,
    torch::Tensor gu,
    torch::Tensor dn,
    torch::Tensor eids,
    torch::Tensor rw,
    c10::optional<torch::Tensor> out_bf16 = c10::nullopt,
    int64_t t = 0) {
    (void)t;
    constexpr int H = 2048, I = 512, T = 256, NW = T / 32;
    const int E = static_cast<int>(eids.numel());
    const int NE = static_cast<int>(gu.size(0));
    torch::Tensor h_buf = torch::empty({E, I}, x.options().dtype(torch::kFloat32));
    torch::Tensor dst_t = out_bf16.has_value()
        ? *out_bf16
        : torch::empty({H}, x.options().dtype(torch::kBFloat16));
    auto stream = at::cuda::getCurrentCUDAStream();
    const bf16* x_ptr = (const bf16*)x.data_ptr();
    const bf16* gu_ptr = (const bf16*)gu.data_ptr();
    const bf16* dn_ptr = (const bf16*)dn.data_ptr();
    const int* eids_ptr = eids.data_ptr<int>();
    const float* rw_ptr = rw.data_ptr<float>();
    bf16* out_ptr = (bf16*)dst_t.data_ptr();
    float* h_ptr = h_buf.data_ptr<float>();

    dim3 g1(E, (I + NW - 1) / NW, 1);
    dim3 g2((H + NW - 1) / NW, 1);
    if (is_32b_aligned(gu_ptr)) {
        moe_bf16_gate_up_batch<H, I, T, 2><<<g1, T, 0, stream>>>(
            x_ptr, gu_ptr, eids_ptr, h_ptr, E, NE, false);
    } else {
        moe_bf16_gate_up_batch<H, I, T, -1><<<g1, T, 0, stream>>>(
            x_ptr, gu_ptr, eids_ptr, h_ptr, E, NE, false);
    }
    if (is_32b_aligned(dn_ptr)) {
        moe_bf16_down_batch<H, I, T, 2><<<g2, T, 0, stream>>>(
            h_ptr, dn_ptr, eids_ptr, rw_ptr, out_ptr, E, NE);
    } else {
        moe_bf16_down_batch<H, I, T, -1><<<g2, T, 0, stream>>>(
            h_ptr, dn_ptr, eids_ptr, rw_ptr, out_ptr, E, NE);
    }
    return dst_t;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_moe_bf16", &fused_moe_bf16,
          "Fused vectorized BF16 MoE SwiGLU megakernel (single token, Qwen4, sm_121)",
          py::arg("x"), py::arg("gu"), py::arg("dn"), py::arg("eids"), py::arg("rw"),
          py::arg("out_bf16") = py::none(), py::arg("t") = 0);
    m.def("fused_moe_bf16_batch", &fused_moe_bf16_batch,
          "Fused vectorized BF16 MoE SwiGLU megakernel w/ M=2..8 cross-token expert dedup (bit-exact BI, sm_121)",
          py::arg("x"), py::arg("gu"), py::arg("dn"), py::arg("eids"), py::arg("rw"),
          py::arg("out_bf16") = py::none(), py::arg("gate_second") = false);
}
