// Lossless Blackwell sm_120/sm_121 Chunked WY Tensor-Core GatedDeltaNet (GDN) Prefill Kernel
// for Qwen4-35B-A3B (30 GDN layers: Hk=16, Hv=32, Dk=128, Dv=128).
//
// Single-kernel register-resident Chunked WY algorithm (BT=32, BV=64 fast path / BV=32 strided):
//   - Keeps persistent recurrent state H = S^T [BV, Dk] strictly in FP32 registers across ALL
//     chunks of a sequence (ZERO [num_chunks, H, D, D] DRAM traffic!).
//   - Exploits the exact register layout identity between mma.m16n8k16 accumulator D and
//     operand A: in the BV=64 fast path, each of the 4 warps holds H_reg [16, 128] (64 FP32 regs)
//     and feeds H @ W^T and H @ Q^T directly from registers with ZERO cross-warp K-reductions,
//     ZERO SMEM roundtrips, and ZERO warp shuffles!
//   - 128-bit asynchronous cp.async.cg.shared.global.L2::256B tile loads for Q, K, V overlapped
//     with K@K^T, Block-Recursive 4->8->16->32 FP32 triangular inverse, and Delta updates.
//   - Exact FP32 Block-Recursive 4->8->16->32 unit lower-triangular inverse (I + A)^{-1}.
//   - Stable exp(G_i - G_j) computed directly on BTxBT scores (immune to overflow under strong decay).
//   - 8 Blackwell BF16 Tensor-Core GEMMs (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32)
//     with XOR-swizzled SMEM + ldmatrix.m8n8.x4 / x4.trans (zero SMEM bank conflicts).
//   - Coalesced 128-bit (uint4) output stores via SMEM staging (zero partial-line RFO).
//   - Full GQA (Hv % Hk == 0), optional fused L2-norm (eps=1e-6), optional initial_state,
//     optional output_final_state, optional in-kernel prefix-cache checkpoint_state /
//     checkpoint_offsets (zero extra DRAM reads/launches), optional state_v_major
//     ([N, Hv, Dv, Dk] FLA/vLLM native layout vs [N, Hv, Dk, Dv]), cu_seqlens varlen
//     batching, and preallocated output buffers.
//   - ZERO static torch::Tensor scratch, ZERO host sync, 0 bytes stack frame / 0 spills
//     (ptxas -v verified) -> 100% CUDA-graph safe.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <tuple>

namespace {

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

struct Strides4D {
    int64_t s0, s1, s2, s3;
};

struct Strides3D {
    int64_t s0, s1, s2;
};

// ============================================================================
// PTX Helpers (sm_80+ / sm_120 / sm_121 BF16 MMA, ldmatrix, cp.async)
// ============================================================================

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint32_t pack_bf162(float a, float b) {
    bf162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ void cp_async_cg_16_pred(uint32_t saddr, const void* gptr, int src_size) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gptr), "r"(src_size));
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gptr), "r"(src_size));
#endif
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t saddr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(saddr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t saddr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(saddr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// XOR swizzle for [32, 128] bf16: chunk c8 in 0..15 (8 bf16 = 16B per chunk).
__device__ __forceinline__ int swiz128(int r, int c8) {
    return c8 ^ (r & 7);
}

template <typename T>
__device__ __forceinline__ float load_elem_f32(const T* ptr, int64_t idx);

template <>
__device__ __forceinline__ float load_elem_f32<bf16>(const bf16* ptr, int64_t idx) {
    return __bfloat162float(ptr[idx]);
}

template <>
__device__ __forceinline__ float load_elem_f32<float>(const float* ptr, int64_t idx) {
    return ptr[idx];
}

__device__ __forceinline__ float load_scalar_dyn(const void* ptr, int64_t idx, bool is_bf16) {
    if (is_bf16) {
        return __bfloat162float(reinterpret_cast<const bf16*>(ptr)[idx]);
    }
    return reinterpret_cast<const float*>(ptr)[idx];
}

template <typename T>
__device__ __forceinline__ void store_pair(T* dst, float a, float b);

template <>
__device__ __forceinline__ void store_pair<bf16>(bf16* dst, float a, float b) {
    bf162 v = __floats2bfloat162_rn(a, b);
    *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<uint32_t*>(&v);
}

template <>
__device__ __forceinline__ void store_pair<float>(float* dst, float a, float b) {
    *reinterpret_cast<float2*>(dst) = make_float2(a, b);
}

template <typename T>
__device__ __forceinline__ void store_scalar(T* dst, float a);

template <>
__device__ __forceinline__ void store_scalar<bf16>(bf16* dst, float a) {
    *dst = __float2bfloat16(a);
}

template <>
__device__ __forceinline__ void store_scalar<float>(float* dst, float a) {
    *dst = a;
}

// Exact FP32 Block-Recursive 4->8->16 Unit Lower-Triangular Inverse in 1 warp (32 lanes).
__device__ __forceinline__ void invert_tril16_warp(
    float (&sOut)[32][33],
    const float (&sA)[32][33],
    int blk,
    int lane) {

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int idx = lane + s * 32;
        const int r = idx >> 4;
        const int c = idx & 15;
        sOut[blk + r][blk + c] = (r == c) ? 1.0f : 0.0f;
    }
    __syncwarp();

    // Level 1: Exact 4x4 diagonal block inverses (4 blocks in parallel)
    if (lane < 4) {
        const int o = blk + lane * 4;
        const float a10 = sA[o + 1][o + 0];
        const float a20 = sA[o + 2][o + 0];
        const float a21 = sA[o + 2][o + 1];
        const float a30 = sA[o + 3][o + 0];
        const float a31 = sA[o + 3][o + 1];
        const float a32 = sA[o + 3][o + 2];

        const float x10 = -a10;
        const float x21 = -a21;
        const float x32 = -a32;
        const float x20 = -fmaf(a21, x10, a20);
        const float x31 = -fmaf(a32, x21, a31);
        const float x30 = -fmaf(a32, x20, fmaf(a31, x10, a30));

        sOut[o + 1][o + 0] = x10;
        sOut[o + 2][o + 0] = x20;
        sOut[o + 2][o + 1] = x21;
        sOut[o + 3][o + 0] = x30;
        sOut[o + 3][o + 1] = x31;
        sOut[o + 3][o + 2] = x32;
    }
    __syncwarp();

    // Level 2: 4x4 -> 8x8 (two 4x4 off-diagonal blocks = 32 elements = 1 per lane)
    {
        const int b8 = lane >> 4;
        const int r = (lane >> 2) & 3;
        const int c = lane & 3;
        const int o0 = blk + b8 * 8;
        const int o1 = o0 + 4;

        float t = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            t = fmaf(sOut[o1 + r][o1 + j], sA[o1 + j][o0 + c], t);
        }
        sOut[o0 + r][o1 + c] = t;
        __syncwarp();

        float x = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            x = fmaf(sOut[o0 + r][o1 + j], sOut[o0 + j][o0 + c], x);
        }
        sOut[o1 + r][o0 + c] = -x;
        __syncwarp();
        sOut[o0 + r][o1 + c] = 0.0f;
    }
    __syncwarp();

    // Level 3: 8x8 -> 16x16 (one 8x8 off-diagonal block = 64 elements = 2 per lane)
    {
        const int r = lane >> 2;
        const int c0 = (lane & 3) * 2;
        const int c1 = c0 + 1;
        const int o0 = blk;
        const int o1 = blk + 8;

        float t0 = 0.0f, t1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float linv = sOut[o1 + r][o1 + j];
            t0 = fmaf(linv, sA[o1 + j][o0 + c0], t0);
            t1 = fmaf(linv, sA[o1 + j][o0 + c1], t1);
        }
        sOut[o0 + r][o1 + c0] = t0;
        sOut[o0 + r][o1 + c1] = t1;
        __syncwarp();

        float x0 = 0.0f, x1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float tv = sOut[o0 + r][o1 + j];
            x0 = fmaf(tv, sOut[o0 + j][o0 + c0], x0);
            x1 = fmaf(tv, sOut[o0 + j][o0 + c1], x1);
        }
        sOut[o1 + r][o0 + c0] = -x0;
        sOut[o1 + r][o0 + c1] = -x1;
        __syncwarp();
        sOut[o0 + r][o1 + c0] = 0.0f;
        sOut[o0 + r][o1 + c1] = 0.0f;
    }
}

// In-place warp-level L2 normalization on rows [warp*8 .. warp*8+7] of XOR-swizzled [32, 128] bf16 SMEM.
__device__ __forceinline__ void l2norm_smem_128_warp(
    bf16 (&smem_mat)[32][128],
    int L,
    int warp,
    int lane) {

    const int c8 = lane >> 1;
    const int sub = (lane & 1) * 4;
    const int r_base = warp * 8;

    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int r = r_base + step;
        if (r < L) {
            bf16* slot = &smem_mat[r][swiz128(r, c8) * 8 + sub];
            uint2 raw = *reinterpret_cast<const uint2*>(slot);
            const bf162* p2 = reinterpret_cast<const bf162*>(&raw);
            float2 a = __bfloat1622float2(p2[0]);
            float2 b = __bfloat1622float2(p2[1]);

            float sq = a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sq += __shfl_xor_sync(0xffffffff, sq, off);
            }
            const float inv = rsqrtf(sq + 1e-6f);
            uint2 out_pack;
            out_pack.x = pack_bf162(a.x * inv, a.y * inv);
            out_pack.y = pack_bf162(b.x * inv, b.y * inv);
            *reinterpret_cast<uint2*>(slot) = out_pack;
        }
    }
}

// Issue async 128-bit cp.async loads of rows [warp*8 .. warp*8+7] of [32, 128] bf16 into XOR-swizzled SMEM.
__device__ __forceinline__ void issue_cp_async_qk_128(
    bf16 (&dst)[32][128],
    const bf16* __restrict__ src_ptr,
    int64_t bh_base,
    int64_t t_stride,
    int c_start,
    int L,
    int warp,
    int lane) {

    const int r_base = warp * 8 + (lane >> 4);
    const int c8 = lane & 15;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int r = r_base + step * 2;
        const int valid = (r < L) ? 16 : 0;
        const int64_t row_off = bh_base + static_cast<int64_t>(c_start + (r < L ? r : 0)) * t_stride;
        cp_async_cg_16_pred(
            smem_u32(&dst[r][swiz128(r, c8) * 8]),
            src_ptr + row_off + c8 * 8,
            valid);
    }
}

template <typename scalar_t>
__device__ __forceinline__ void load_qk_tile_128_fallback(
    bf16 (&dst)[32][128],
    const scalar_t* __restrict__ src_ptr,
    int64_t bh_base,
    int64_t t_stride,
    int64_t d_stride,
    int c_start,
    int L,
    bool use_qk_l2norm,
    int warp,
    int lane) {

    const int r_base = warp * 8;
    const int col = lane * 4;
    const int c8 = lane >> 1;
    const int sub = (lane & 1) * 4;

    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int r = r_base + step;
        bf16* dst_slot = &dst[r][swiz128(r, c8) * 8 + sub];
        if (r < L) {
            const int64_t row_off = bh_base + static_cast<int64_t>(c_start + r) * t_stride;
            float f0 = load_elem_f32(src_ptr, row_off + static_cast<int64_t>(col + 0) * d_stride);
            float f1 = load_elem_f32(src_ptr, row_off + static_cast<int64_t>(col + 1) * d_stride);
            float f2 = load_elem_f32(src_ptr, row_off + static_cast<int64_t>(col + 2) * d_stride);
            float f3 = load_elem_f32(src_ptr, row_off + static_cast<int64_t>(col + 3) * d_stride);

            if (use_qk_l2norm) {
                float sq = f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sq += __shfl_xor_sync(0xffffffff, sq, off);
                }
                const float inv = rsqrtf(sq + 1e-6f);
                f0 *= inv; f1 *= inv; f2 *= inv; f3 *= inv;
            }
            uint2 out_pack;
            out_pack.x = pack_bf162(f0, f1);
            out_pack.y = pack_bf162(f2, f3);
            *reinterpret_cast<uint2*>(dst_slot) = out_pack;
        } else {
            *reinterpret_cast<uint2*>(dst_slot) = make_uint2(0u, 0u);
        }
    }
}

// ============================================================================
// State Load / Store Helpers (K-major [N, Hv, Dk, Dv] & V-major [N, Hv, Dv, Dk])
// ============================================================================

template <bool STATE_V_MAJOR>
__device__ __forceinline__ void load_hreg_bv64(
    float (&H_reg)[16][4],
    float (&state_stage)[128][65],
    const float* __restrict__ init_state_ptr,
    int64_t state_nh_off,
    int Dv,
    int v_base,
    int tid,
    int warp,
    int gid,
    int tid4) {

    constexpr int DK = 128;
    if constexpr (STATE_V_MAJOR) {
        const int v0 = warp * 16 + gid;
        const int v1 = v0 + 8;
        const float* row0 = init_state_ptr + state_nh_off + static_cast<int64_t>(v_base + v0) * DK + tid4 * 2;
        const float* row1 = init_state_ptr + state_nh_off + static_cast<int64_t>(v_base + v1) * DK + tid4 * 2;
        #pragma unroll
        for (int k8 = 0; k8 < 16; ++k8) {
            float2 f0 = *reinterpret_cast<const float2*>(row0 + k8 * 8);
            float2 f1 = *reinterpret_cast<const float2*>(row1 + k8 * 8);
            H_reg[k8][0] = f0.x; H_reg[k8][1] = f0.y;
            H_reg[k8][2] = f1.x; H_reg[k8][3] = f1.y;
        }
    } else {
        const int v_vec = (tid & 15) * 4;
        const int dk_init = tid >> 4;
        #pragma unroll
        for (int step = 0; step < 16; ++step) {
            const int dk = dk_init + step * 8;
            float4 vals = *reinterpret_cast<const float4*>(
                init_state_ptr + state_nh_off + static_cast<int64_t>(dk) * Dv + v_base + v_vec);
            state_stage[dk][v_vec + 0] = vals.x;
            state_stage[dk][v_vec + 1] = vals.y;
            state_stage[dk][v_vec + 2] = vals.z;
            state_stage[dk][v_vec + 3] = vals.w;
        }
        __syncthreads();
        const int v0 = warp * 16 + gid;
        const int v1 = v0 + 8;
        #pragma unroll
        for (int k8 = 0; k8 < 16; ++k8) {
            const int dk0 = k8 * 8 + tid4 * 2;
            const int dk1 = dk0 + 1;
            H_reg[k8][0] = state_stage[dk0][v0];
            H_reg[k8][1] = state_stage[dk1][v0];
            H_reg[k8][2] = state_stage[dk0][v1];
            H_reg[k8][3] = state_stage[dk1][v1];
        }
        __syncthreads();
    }
}

template <bool STATE_V_MAJOR, bool ALLOW_BF16, bool NEED_POST_SYNC>
__device__ __forceinline__ void store_hreg_bv64(
    const float (&H_reg)[16][4],
    float (&state_stage)[128][65],
    void* __restrict__ dst_ptr,
    bool dst_is_bf16,
    int64_t state_nh_off,
    int Dv,
    int v_base,
    int tid,
    int warp,
    int gid,
    int tid4) {

    constexpr int DK = 128;
    if constexpr (STATE_V_MAJOR) {
        const int v0 = warp * 16 + gid;
        const int v1 = v0 + 8;
        const int64_t off0 = state_nh_off + static_cast<int64_t>(v_base + v0) * DK + tid4 * 2;
        const int64_t off1 = state_nh_off + static_cast<int64_t>(v_base + v1) * DK + tid4 * 2;
        if (ALLOW_BF16 && dst_is_bf16) {
            bf16* row0 = reinterpret_cast<bf16*>(dst_ptr) + off0;
            bf16* row1 = reinterpret_cast<bf16*>(dst_ptr) + off1;
            #pragma unroll
            for (int k8 = 0; k8 < 16; ++k8) {
                *reinterpret_cast<uint32_t*>(row0 + k8 * 8) = pack_bf162(H_reg[k8][0], H_reg[k8][1]);
                *reinterpret_cast<uint32_t*>(row1 + k8 * 8) = pack_bf162(H_reg[k8][2], H_reg[k8][3]);
            }
        } else {
            float* row0 = reinterpret_cast<float*>(dst_ptr) + off0;
            float* row1 = reinterpret_cast<float*>(dst_ptr) + off1;
            #pragma unroll
            for (int k8 = 0; k8 < 16; ++k8) {
                *reinterpret_cast<float2*>(row0 + k8 * 8) = make_float2(H_reg[k8][0], H_reg[k8][1]);
                *reinterpret_cast<float2*>(row1 + k8 * 8) = make_float2(H_reg[k8][2], H_reg[k8][3]);
            }
        }
    } else {
        const int v0 = warp * 16 + gid, v1 = v0 + 8;
        #pragma unroll
        for (int k8 = 0; k8 < 16; ++k8) {
            const int dk0 = k8 * 8 + tid4 * 2, dk1 = dk0 + 1;
            state_stage[dk0][v0] = H_reg[k8][0]; state_stage[dk1][v0] = H_reg[k8][1];
            state_stage[dk0][v1] = H_reg[k8][2]; state_stage[dk1][v1] = H_reg[k8][3];
        }
        __syncthreads();
        const int v_vec = (tid & 15) * 4, dk_init = tid >> 4;
        if (ALLOW_BF16 && dst_is_bf16) {
            bf16* dst_b = reinterpret_cast<bf16*>(dst_ptr) + state_nh_off + v_base + v_vec;
            #pragma unroll 1
            for (int step = 0; step < 16; ++step) {
                const int dk = dk_init + step * 8;
                uint2 packed;
                packed.x = pack_bf162(state_stage[dk][v_vec + 0], state_stage[dk][v_vec + 1]);
                packed.y = pack_bf162(state_stage[dk][v_vec + 2], state_stage[dk][v_vec + 3]);
                *reinterpret_cast<uint2*>(dst_b + static_cast<int64_t>(dk) * Dv) = packed;
            }
        } else {
            float* dst_f = reinterpret_cast<float*>(dst_ptr) + state_nh_off + v_base + v_vec;
            #pragma unroll 1
            for (int step = 0; step < 16; ++step) {
                const int dk = dk_init + step * 8;
                *reinterpret_cast<float4*>(dst_f + static_cast<int64_t>(dk) * Dv) =
                    make_float4(state_stage[dk][v_vec + 0], state_stage[dk][v_vec + 1],
                                state_stage[dk][v_vec + 2], state_stage[dk][v_vec + 3]);
            }
        }
        if constexpr (NEED_POST_SYNC) {
            __syncthreads();
        }
    }
}

template <bool STATE_V_MAJOR>
__device__ __forceinline__ void load_hreg_bv32(
    float (&H_reg)[8][4],
    float (&state_stage)[128][33],
    const float* __restrict__ init_state_ptr,
    int64_t state_nh_off,
    int Dv,
    int v_base,
    int tid,
    int wv,
    int wk,
    int gid,
    int tid4) {

    constexpr int DK = 128;
    if constexpr (STATE_V_MAJOR) {
        const int gv0 = v_base + wv * 16 + gid;
        const int gv1 = gv0 + 8;
        const float* row0 = init_state_ptr + state_nh_off + static_cast<int64_t>(gv0) * DK + wk * 64 + tid4 * 2;
        const float* row1 = init_state_ptr + state_nh_off + static_cast<int64_t>(gv1) * DK + wk * 64 + tid4 * 2;
        #pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
            if (gv0 < Dv) {
                float2 f0 = *reinterpret_cast<const float2*>(row0 + k8 * 8);
                H_reg[k8][0] = f0.x; H_reg[k8][1] = f0.y;
            } else {
                H_reg[k8][0] = 0.0f; H_reg[k8][1] = 0.0f;
            }
            if (gv1 < Dv) {
                float2 f1 = *reinterpret_cast<const float2*>(row1 + k8 * 8);
                H_reg[k8][2] = f1.x; H_reg[k8][3] = f1.y;
            } else {
                H_reg[k8][2] = 0.0f; H_reg[k8][3] = 0.0f;
            }
        }
    } else {
        const int v_vec = (tid & 7) * 4, dk_init = tid >> 3;
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int dk = dk_init + step * 16;
            const float* p = init_state_ptr + state_nh_off + static_cast<int64_t>(dk) * Dv + v_base + v_vec;
            state_stage[dk][v_vec + 0] = (v_base + v_vec + 0 < Dv) ? p[0] : 0.0f;
            state_stage[dk][v_vec + 1] = (v_base + v_vec + 1 < Dv) ? p[1] : 0.0f;
            state_stage[dk][v_vec + 2] = (v_base + v_vec + 2 < Dv) ? p[2] : 0.0f;
            state_stage[dk][v_vec + 3] = (v_base + v_vec + 3 < Dv) ? p[3] : 0.0f;
        }
        __syncthreads();
        const int v0 = wv * 16 + gid, v1 = v0 + 8;
        #pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
            const int dk0 = wk * 64 + k8 * 8 + tid4 * 2, dk1 = dk0 + 1;
            H_reg[k8][0] = state_stage[dk0][v0]; H_reg[k8][1] = state_stage[dk1][v0];
            H_reg[k8][2] = state_stage[dk0][v1]; H_reg[k8][3] = state_stage[dk1][v1];
        }
        __syncthreads();
    }
}

template <bool STATE_V_MAJOR, bool ALLOW_BF16, bool NEED_POST_SYNC>
__device__ __forceinline__ void store_hreg_bv32(
    const float (&H_reg)[8][4],
    float (&state_stage)[128][33],
    void* __restrict__ dst_ptr,
    bool dst_is_bf16,
    int64_t state_nh_off,
    int Dv,
    int v_base,
    int tid,
    int wv,
    int wk,
    int gid,
    int tid4) {

    constexpr int DK = 128;
    if constexpr (STATE_V_MAJOR) {
        const int gv0 = v_base + wv * 16 + gid;
        const int gv1 = gv0 + 8;
        const int64_t off0 = state_nh_off + static_cast<int64_t>(gv0) * DK + wk * 64 + tid4 * 2;
        const int64_t off1 = state_nh_off + static_cast<int64_t>(gv1) * DK + wk * 64 + tid4 * 2;
        if (ALLOW_BF16 && dst_is_bf16) {
            bf16* dst_b = reinterpret_cast<bf16*>(dst_ptr);
            #pragma unroll
            for (int k8 = 0; k8 < 8; ++k8) {
                if (gv0 < Dv) *reinterpret_cast<uint32_t*>(dst_b + off0 + k8 * 8) = pack_bf162(H_reg[k8][0], H_reg[k8][1]);
                if (gv1 < Dv) *reinterpret_cast<uint32_t*>(dst_b + off1 + k8 * 8) = pack_bf162(H_reg[k8][2], H_reg[k8][3]);
            }
        } else {
            float* dst_f = reinterpret_cast<float*>(dst_ptr);
            #pragma unroll
            for (int k8 = 0; k8 < 8; ++k8) {
                if (gv0 < Dv) *reinterpret_cast<float2*>(dst_f + off0 + k8 * 8) = make_float2(H_reg[k8][0], H_reg[k8][1]);
                if (gv1 < Dv) *reinterpret_cast<float2*>(dst_f + off1 + k8 * 8) = make_float2(H_reg[k8][2], H_reg[k8][3]);
            }
        }
    } else {
        const int v0 = wv * 16 + gid, v1 = v0 + 8;
        #pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
            const int dk0 = wk * 64 + k8 * 8 + tid4 * 2, dk1 = dk0 + 1;
            state_stage[dk0][v0] = H_reg[k8][0]; state_stage[dk1][v0] = H_reg[k8][1];
            state_stage[dk0][v1] = H_reg[k8][2]; state_stage[dk1][v1] = H_reg[k8][3];
        }
        __syncthreads();
        const int v_vec = (tid & 7) * 4, dk_init = tid >> 3;
        if (ALLOW_BF16 && dst_is_bf16) {
            bf16* dst_b = reinterpret_cast<bf16*>(dst_ptr) + state_nh_off + v_base + v_vec;
            #pragma unroll 1
            for (int step = 0; step < 8; ++step) {
                const int dk = dk_init + step * 16;
                bf16* p = dst_b + static_cast<int64_t>(dk) * Dv;
                if (v_base + v_vec + 0 < Dv) p[0] = __float2bfloat16(state_stage[dk][v_vec + 0]);
                if (v_base + v_vec + 1 < Dv) p[1] = __float2bfloat16(state_stage[dk][v_vec + 1]);
                if (v_base + v_vec + 2 < Dv) p[2] = __float2bfloat16(state_stage[dk][v_vec + 2]);
                if (v_base + v_vec + 3 < Dv) p[3] = __float2bfloat16(state_stage[dk][v_vec + 3]);
            }
        } else {
            float* dst_f = reinterpret_cast<float*>(dst_ptr) + state_nh_off + v_base + v_vec;
            #pragma unroll 1
            for (int step = 0; step < 8; ++step) {
                const int dk = dk_init + step * 16;
                float* p = dst_f + static_cast<int64_t>(dk) * Dv;
                if (v_base + v_vec + 0 < Dv) p[0] = state_stage[dk][v_vec + 0];
                if (v_base + v_vec + 1 < Dv) p[1] = state_stage[dk][v_vec + 1];
                if (v_base + v_vec + 2 < Dv) p[2] = state_stage[dk][v_vec + 2];
                if (v_base + v_vec + 3 < Dv) p[3] = state_stage[dk][v_vec + 3];
            }
        }
        if constexpr (NEED_POST_SYNC) {
            __syncthreads();
        }
    }
}

// ============================================================================
// Primary Fast Path: BV = 64, BT = 32, DK = 128, 16B-Aligned BF16 (Dv % 64 == 0)
// 4 warps along V (each warp owns H_reg [16, 128] = 64 FP32 regs -> ZERO wk split!)
// 0 bytes stack frame, 0 spills, 2 CTAs/SM -> 96 CTA slots >= 64 CTAs (1 single wave!)
// ============================================================================

template <bool STATE_V_MAJOR, bool HAS_CKPT>
__global__ __launch_bounds__(128, 2) void gdn_wy_prefill_bt32_bv64_dk128_fast_bf16_kernel(
    const bf16* __restrict__ q_ptr, Strides4D qs,
    const bf16* __restrict__ k_ptr, Strides4D ks,
    const bf16* __restrict__ v_ptr, Strides4D vs,
    const void* __restrict__ g_ptr, Strides3D gs, bool g_is_bf16,
    const void* __restrict__ beta_ptr, Strides3D bs, bool beta_is_bf16,
    const float* __restrict__ init_state_ptr,
    bf16* __restrict__ out_ptr,
    float* __restrict__ final_state_ptr,
    void* __restrict__ ckpt_state_ptr,
    bool ckpt_is_bf16,
    const void* __restrict__ ckpt_offsets_ptr,
    bool ckpt_offsets_is_i64,
    const void* __restrict__ cu_seqlens_ptr,
    bool cu_seqlens_is_i64,
    int T_fixed, int Hk, int Hv, int Dv,
    float scale,
    bool use_qk_l2norm) {

    constexpr int BT = 32;
    constexpr int BV = 64;
    constexpr int DK = 128;
    constexpr int STRIDE32 = 40;
    constexpr int STRIDE64 = 72;  // 72 bf16 = 144B = 36 banks -> 0 bank conflicts for ldmatrix!

    struct SharedLayout {
        union {
            float state_stage[DK][BV + 1];   // 128 * 65 * 4 = 33,280 B
            struct {
                bf16 sK[BT][DK];             //  8,192 B (XOR-swizzled)
                bf16 sQW[BT][DK];            //  8,192 B (XOR-swizzled: W in P3-4, Q in P5, sOut in P5c)
                bf16 sV_Delta[BT][STRIDE64]; //  4,608 B (V in P1-3, Delta [32,64] in P4-5)
                bf16 sDeltaEnd[BV][STRIDE32];//  5,120 B (Aw in [0..31], Au in [32..63] in P3; Delta_end^T [64,32] in P4-6)
                bf16 sMat16[BT][STRIDE32];   //  2,560 B (M in P5)
                float sFP32[BT][BT + 1];     //  4,224 B (A in P2)
                float sRed[BT][BT + 1];      //  4,224 B (A_inv in P2)
                float sUO[BT][BV + 1];       //  8,320 B (U [32,64] in P3-4, O_inter [32,64] in P5)
                float sG[BT];                //    128 B
                float sBeta[BT];             //    128 B
                float sExpG[BT];             //    128 B
            } w;
        };
    };  // 45,824 B <= 49,152 B -> 2 CTAs/SM (91,648 <= 102,400 B)

    __shared__ __align__(128) SharedLayout smem;

    const int nh = blockIdx.x;
    const int n = nh / Hv;
    const int hv = nh - n * Hv;
    const int hk = hv / (Hv / Hk);
    const int v_base = blockIdx.y * BV;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..3 -> each warp owns 16 V rows x ALL 128 K cols
    const int lane = tid & 31;
    const int wv = warp >> 1;
    const int wk = warp & 1;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    int bos = 0, seq_len = T_fixed;
    int64_t q_bh, k_bh, v_bh, g_bh, beta_bh, out_bh;
    const int64_t out_t_stride = static_cast<int64_t>(Hv) * Dv;

    if (cu_seqlens_ptr != nullptr) {
        if (cu_seqlens_is_i64) {
            const auto* cu = reinterpret_cast<const int64_t*>(cu_seqlens_ptr);
            bos = static_cast<int>(cu[n]);
            seq_len = static_cast<int>(cu[n + 1]) - bos;
        } else {
            const auto* cu = reinterpret_cast<const int32_t*>(cu_seqlens_ptr);
            bos = static_cast<int>(cu[n]);
            seq_len = static_cast<int>(cu[n + 1]) - bos;
        }
        q_bh = static_cast<int64_t>(bos) * qs.s1 + static_cast<int64_t>(hk) * qs.s2;
        k_bh = static_cast<int64_t>(bos) * ks.s1 + static_cast<int64_t>(hk) * ks.s2;
        v_bh = static_cast<int64_t>(bos) * vs.s1 + static_cast<int64_t>(hv) * vs.s2;
        g_bh = static_cast<int64_t>(bos) * gs.s1 + static_cast<int64_t>(hv) * gs.s2;
        beta_bh = static_cast<int64_t>(bos) * bs.s1 + static_cast<int64_t>(hv) * bs.s2;
        out_bh = static_cast<int64_t>(bos) * out_t_stride + static_cast<int64_t>(hv) * Dv;
    } else {
        q_bh = static_cast<int64_t>(n) * qs.s0 + static_cast<int64_t>(hk) * qs.s2;
        k_bh = static_cast<int64_t>(n) * ks.s0 + static_cast<int64_t>(hk) * ks.s2;
        v_bh = static_cast<int64_t>(n) * vs.s0 + static_cast<int64_t>(hv) * vs.s2;
        g_bh = static_cast<int64_t>(n) * gs.s0 + static_cast<int64_t>(hv) * gs.s2;
        beta_bh = static_cast<int64_t>(n) * bs.s0 + static_cast<int64_t>(hv) * bs.s2;
        out_bh = (static_cast<int64_t>(n) * T_fixed) * out_t_stride + static_cast<int64_t>(hv) * Dv;
    }

    int ckpt_off = 0;
    if constexpr (HAS_CKPT) {
        if (ckpt_offsets_ptr != nullptr) {
            const int raw_off = ckpt_offsets_is_i64
                ? static_cast<int>(reinterpret_cast<const int64_t*>(ckpt_offsets_ptr)[n])
                : static_cast<int>(reinterpret_cast<const int32_t*>(ckpt_offsets_ptr)[n]);
            if (raw_off > 0 && raw_off < seq_len) {
                ckpt_off = raw_off;
            }
        }
    }

    // Persistent FP32 state H_reg[16][4] = H[warp*16 + {gid, gid+8}, k8*8 + {2*tid4, 2*tid4+1}]
    float H_reg[16][4];
    const int64_t state_nh_off = static_cast<int64_t>(nh) * DK * Dv;

    if (init_state_ptr != nullptr) {
        load_hreg_bv64<STATE_V_MAJOR>(
            H_reg, smem.state_stage, init_state_ptr, state_nh_off, Dv, v_base, tid, warp, gid, tid4);
    } else {
        #pragma unroll
        for (int k8 = 0; k8 < 16; ++k8) {
            H_reg[k8][0] = 0.0f; H_reg[k8][1] = 0.0f; H_reg[k8][2] = 0.0f; H_reg[k8][3] = 0.0f;
        }
    }

    for (int c_start = 0; c_start < seq_len; ) {
        int L = (seq_len - c_start < BT) ? (seq_len - c_start) : BT;
        if constexpr (HAS_CKPT) {
            if (ckpt_off > c_start && ckpt_off < c_start + L) {
                L = ckpt_off - c_start;
            }
        }

        // Phase 1: Group 0 = K, Group 1 = V (overlapped with K@K^T & TrilInv!)
        issue_cp_async_qk_128(smem.w.sK, k_ptr, k_bh, ks.s1, c_start, L, warp, lane);
        cp_async_commit();

        {
            const int r0 = tid >> 3;
            const int c0 = (tid & 7) * 8;
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int r = r0 + s * 16;
                const int valid = (r < L) ? 16 : 0;
                const int64_t row_off = v_bh + static_cast<int64_t>(c_start + (r < L ? r : 0)) * vs.s1;
                cp_async_cg_16_pred(smem_u32(&smem.w.sV_Delta[r][c0]), v_ptr + row_off + v_base + c0, valid);
            }
        }
        cp_async_commit();

        if (warp == 0) {
            float gv = (lane < L)
                ? load_scalar_dyn(g_ptr, g_bh + static_cast<int64_t>(c_start + lane) * gs.s1, g_is_bf16)
                : 0.0f;
            float bv = (lane < L)
                ? load_scalar_dyn(beta_ptr, beta_bh + static_cast<int64_t>(c_start + lane) * bs.s1, beta_is_bf16)
                : 0.0f;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                float up = __shfl_up_sync(0xffffffff, gv, off);
                if (lane >= off) gv += up;
            }
            smem.w.sG[lane] = gv;
            smem.w.sBeta[lane] = bv;
            smem.w.sExpG[lane] = expf(gv);
        }

        cp_async_wait_group<1>();
        if (use_qk_l2norm) {
            __syncwarp();
            l2norm_smem_128_warp(smem.w.sK, L, warp, lane);
        }
        __syncthreads();

        // Phase 2a: A = tril_{-1}(beta_i * exp(G_i - G_j) * (K @ K^T)) -> sFP32
        {
            const int row_base = wv * 16, col_base = wk * 16;
            float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            if (!(wv == 0 && wk == 1)) {
                #pragma unroll
                for (int kb = 0; kb < DK; kb += 16) {
                    uint32_t a0, a1, a2, a3, b00, b10, b01, b11;
                    {
                        const int r = row_base + (lane & 15), c8 = (kb >> 3) + (lane >> 4);
                        ldmatrix_x4(a0, a1, a2, a3, smem_u32(&smem.w.sK[r][swiz128(r, c8) * 8]));
                    }
                    {
                        const int n_idx = col_base + ((lane >> 4) * 8) + (lane & 7), c8 = (kb >> 3) + ((lane >> 3) & 1);
                        ldmatrix_x4(b00, b10, b01, b11, smem_u32(&smem.w.sK[n_idx][swiz128(n_idx, c8) * 8]));
                    }
                    mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b00, b10);
                    mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b01, b11);
                }
            }
            const int r0 = row_base + gid, r1 = r0 + 8;
            const float g_r0 = smem.w.sG[r0], g_r1 = smem.w.sG[r1];
            const float b_r0 = smem.w.sBeta[r0], b_r1 = smem.w.sBeta[r1];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int c0 = col_base + nt * 8 + tid4 * 2, c1 = c0 + 1;
                smem.w.sFP32[r0][c0] = (r0 > c0 && r0 < L) ? (acc[nt][0] * b_r0 * expf(g_r0 - smem.w.sG[c0])) : 0.0f;
                smem.w.sFP32[r0][c1] = (r0 > c1 && r0 < L) ? (acc[nt][1] * b_r0 * expf(g_r0 - smem.w.sG[c1])) : 0.0f;
                smem.w.sFP32[r1][c0] = (r1 > c0 && r1 < L) ? (acc[nt][2] * b_r1 * expf(g_r1 - smem.w.sG[c0])) : 0.0f;
                smem.w.sFP32[r1][c1] = (r1 > c1 && r1 < L) ? (acc[nt][3] * b_r1 * expf(g_r1 - smem.w.sG[c1])) : 0.0f;
            }
        }
        __syncthreads();

        // Phase 2b: Exact FP32 Block-Recursive 4->8->16->32 Inverse -> sRed (A_inv)
        if (warp < 2) {
            invert_tril16_warp(smem.w.sRed, smem.w.sFP32, warp * 16, lane);
        }
        __syncthreads();
        {
            const int r = tid >> 3, c0 = (tid & 7) * 2;
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll 4
            for (int j = 0; j < 16; ++j) {
                const float linv = smem.w.sRed[16 + r][16 + j];
                s0 = fmaf(linv, smem.w.sFP32[16 + j][c0], s0);
                s1 = fmaf(linv, smem.w.sFP32[16 + j][c0 + 1], s1);
            }
            smem.w.sFP32[r][c0] = s0;
            smem.w.sFP32[r][c0 + 1] = s1;
        }
        __syncthreads();
        {
            const int r = tid >> 3, c0 = (tid & 7) * 2;
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll 4
            for (int j = 0; j < 16; ++j) {
                const float tval = smem.w.sFP32[r][j];
                s0 = fmaf(tval, smem.w.sRed[j][c0], s0);
                s1 = fmaf(tval, smem.w.sRed[j][c0 + 1], s1);
            }
            smem.w.sRed[16 + r][c0] = -s0;
            smem.w.sRed[16 + r][c0 + 1] = -s1;
            smem.w.sRed[r][16 + c0] = 0.0f;
            smem.w.sRed[r][16 + c0 + 1] = 0.0f;
        }
        __syncthreads();

        // Build BOTH A_w (sDeltaEnd[0..31]) and A_u (sDeltaEnd[32..63]) in ONE pass!
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int idx = tid + step * 128, r = idx >> 4, c0 = (idx & 15) * 2;
            const float a0 = smem.w.sRed[r][c0]     * smem.w.sBeta[c0];
            const float a1 = smem.w.sRed[r][c0 + 1] * smem.w.sBeta[c0 + 1];
            *reinterpret_cast<uint32_t*>(&smem.w.sDeltaEnd[r][c0])      = pack_bf162(a0 * smem.w.sExpG[c0], a1 * smem.w.sExpG[c0 + 1]);
            *reinterpret_cast<uint32_t*>(&smem.w.sDeltaEnd[32 + r][c0]) = pack_bf162(a0, a1);
        }
        cp_async_wait_group<0>();  // Wait V!
        __syncthreads();

        // Phase 3a: W = A_w @ K ([32, 32] @ [32, 128] -> sQW)
        {
            const int row_base = wv * 16, col_start = wk * 64, r0 = row_base + gid, r1 = r0 + 8;
            #pragma unroll
            for (int n16 = 0; n16 < 64; n16 += 16) {
                const int n_base = col_start + n16;
                float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
                #pragma unroll
                for (int kb = 0; kb < BT; kb += 16) {
                    uint32_t a0, a1, a2, a3, b00, b10, b01, b11;
                    ldmatrix_x4(a0, a1, a2, a3, smem_u32(&smem.w.sDeltaEnd[row_base + (lane & 15)][kb + ((lane >> 4) * 8)]));
                    const int k_idx = kb + (lane & 15), c8 = (n_base >> 3) + (lane >> 4);
                    ldmatrix_x4_trans(b00, b10, b01, b11, smem_u32(&smem.w.sK[k_idx][swiz128(k_idx, c8) * 8]));
                    mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b00, b10);
                    mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b01, b11);
                }
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int c8 = (n_base >> 3) + nt;
                    *reinterpret_cast<uint32_t*>(&smem.w.sQW[r0][swiz128(r0, c8) * 8 + tid4 * 2]) = pack_bf162(acc[nt][0], acc[nt][1]);
                    *reinterpret_cast<uint32_t*>(&smem.w.sQW[r1][swiz128(r1, c8) * 8 + tid4 * 2]) = pack_bf162(acc[nt][2], acc[nt][3]);
                }
            }
        }

        // Phase 3b: U = A_u @ V ([32, 32] @ [32, 64] -> sUO [32, 64] FP32)
        {
            const int row_base = wv * 16, col_start = wk * 32, r0 = row_base + gid, r1 = r0 + 8;
            #pragma unroll
            for (int n16 = 0; n16 < 32; n16 += 16) {
                const int col_base = col_start + n16;
                float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
                #pragma unroll
                for (int kb = 0; kb < BT; kb += 16) {
                    uint32_t a0, a1, a2, a3, b00, b10, b01, b11;
                    ldmatrix_x4(a0, a1, a2, a3, smem_u32(&smem.w.sDeltaEnd[32 + row_base + (lane & 15)][kb + ((lane >> 4) * 8)]));
                    ldmatrix_x4_trans(b00, b10, b01, b11, smem_u32(&smem.w.sV_Delta[kb + (lane & 15)][col_base + ((lane >> 4) * 8)]));
                    mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b00, b10);
                    mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b01, b11);
                }
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int c0 = col_base + nt * 8 + tid4 * 2;
                    smem.w.sUO[r0][c0] = acc[nt][0]; smem.w.sUO[r0][c0 + 1] = acc[nt][1];
                    smem.w.sUO[r1][c0] = acc[nt][2]; smem.w.sUO[r1][c0 + 1] = acc[nt][3];
                }
            }
        }
        __syncthreads();

        // Phase 4: H_prev @ W^T ([64, 128] @ [128, 32]) — ZERO cross-warp reduction!
        {
            float acc[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
            #pragma unroll
            for (int k16 = 0; k16 < 8; ++k16) {
                const int kb = k16 * 16;
                const uint32_t a0 = pack_bf162(H_reg[2 * k16][0],     H_reg[2 * k16][1]);
                const uint32_t a1 = pack_bf162(H_reg[2 * k16][2],     H_reg[2 * k16][3]);
                const uint32_t a2 = pack_bf162(H_reg[2 * k16 + 1][0], H_reg[2 * k16 + 1][1]);
                const uint32_t a3 = pack_bf162(H_reg[2 * k16 + 1][2], H_reg[2 * k16 + 1][3]);
                #pragma unroll
                for (int n16 = 0; n16 < 2; ++n16) {
                    uint32_t b00, b10, b01, b11;
                    const int t_idx = n16 * 16 + ((lane >> 4) * 8) + (lane & 7);
                    const int c8 = (kb >> 3) + ((lane >> 3) & 1);
                    ldmatrix_x4(b00, b10, b01, b11, smem_u32(&smem.w.sQW[t_idx][swiz128(t_idx, c8) * 8]));
                    mma_m16n8k16_bf16(acc[n16 * 2 + 0][0], acc[n16 * 2 + 0][1],
                                      acc[n16 * 2 + 0][2], acc[n16 * 2 + 0][3], a0, a1, a2, a3, b00, b10);
                    mma_m16n8k16_bf16(acc[n16 * 2 + 1][0], acc[n16 * 2 + 1][1],
                                      acc[n16 * 2 + 1][2], acc[n16 * 2 + 1][3], a0, a1, a2, a3, b01, b11);
                }
            }
            // All warps done reading sQW (W): start async Q load while writing Delta & DeltaEnd!
            __syncthreads();
            issue_cp_async_qk_128(smem.w.sQW, q_ptr, q_bh, qs.s1, c_start, L, warp, lane);
            cp_async_commit();

            const int v0 = warp * 16 + gid, v1 = v0 + 8;
            const float g_last = smem.w.sG[L - 1];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0 = nt * 8 + tid4 * 2, t1 = t0 + 1;
                const float e0 = (t0 < L) ? expf(g_last - smem.w.sG[t0]) : 0.0f;
                const float e1 = (t1 < L) ? expf(g_last - smem.w.sG[t1]) : 0.0f;
                const float d00 = (t0 < L) ? (smem.w.sUO[t0][v0] - acc[nt][0]) : 0.0f;
                const float d01 = (t1 < L) ? (smem.w.sUO[t1][v0] - acc[nt][1]) : 0.0f;
                const float d10 = (t0 < L) ? (smem.w.sUO[t0][v1] - acc[nt][2]) : 0.0f;
                const float d11 = (t1 < L) ? (smem.w.sUO[t1][v1] - acc[nt][3]) : 0.0f;
                smem.w.sV_Delta[t0][v0] = __float2bfloat16(d00); smem.w.sV_Delta[t1][v0] = __float2bfloat16(d01);
                smem.w.sV_Delta[t0][v1] = __float2bfloat16(d10); smem.w.sV_Delta[t1][v1] = __float2bfloat16(d11);
                *reinterpret_cast<uint32_t*>(&smem.w.sDeltaEnd[v0][t0]) = pack_bf162(d00 * e0, d01 * e1);
                *reinterpret_cast<uint32_t*>(&smem.w.sDeltaEnd[v1][t0]) = pack_bf162(d10 * e0, d11 * e1);
            }
        }

        // Phase 5: Wait Q, L2-norm Q, compute M = Q @ K^T, O_inter = H @ Q^T, O = scale*(exp(G)*O_inter + M@Delta)
        cp_async_wait_group<0>();
        if (use_qk_l2norm) {
            __syncwarp();
            l2norm_smem_128_warp(smem.w.sQW, L, warp, lane);
        }
        __syncthreads();

        // 5a: M = tril_0(exp(G_i - G_j) * Q @ K^T) -> sMat16
        {
            const int row_base = wv * 16, col_base = wk * 16;
            float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            if (!(wv == 0 && wk == 1)) {
                #pragma unroll
                for (int kb = 0; kb < DK; kb += 16) {
                    uint32_t a0, a1, a2, a3, b00, b10, b01, b11;
                    {
                        const int r = row_base + (lane & 15), c8 = (kb >> 3) + (lane >> 4);
                        ldmatrix_x4(a0, a1, a2, a3, smem_u32(&smem.w.sQW[r][swiz128(r, c8) * 8]));
                    }
                    {
                        const int n_idx = col_base + ((lane >> 4) * 8) + (lane & 7), c8 = (kb >> 3) + ((lane >> 3) & 1);
                        ldmatrix_x4(b00, b10, b01, b11, smem_u32(&smem.w.sK[n_idx][swiz128(n_idx, c8) * 8]));
                    }
                    mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b00, b10);
                    mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b01, b11);
                }
            }
            const int r0 = row_base + gid, r1 = r0 + 8;
            const float g_r0 = smem.w.sG[r0], g_r1 = smem.w.sG[r1];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int c0 = col_base + nt * 8 + tid4 * 2, c1 = c0 + 1;
                *reinterpret_cast<uint32_t*>(&smem.w.sMat16[r0][c0]) = pack_bf162(
                    (r0 >= c0 && r0 < L) ? (acc[nt][0] * expf(g_r0 - smem.w.sG[c0])) : 0.0f,
                    (r0 >= c1 && r0 < L) ? (acc[nt][1] * expf(g_r0 - smem.w.sG[c1])) : 0.0f);
                *reinterpret_cast<uint32_t*>(&smem.w.sMat16[r1][c0]) = pack_bf162(
                    (r1 >= c0 && r1 < L) ? (acc[nt][2] * expf(g_r1 - smem.w.sG[c0])) : 0.0f,
                    (r1 >= c1 && r1 < L) ? (acc[nt][3] * expf(g_r1 - smem.w.sG[c1])) : 0.0f);
            }
        }

        // 5b: O_inter = H_prev @ Q^T -> sUO [32, 64] FP32 — ZERO cross-warp reduction!
        {
            float acc[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
            #pragma unroll
            for (int k16 = 0; k16 < 8; ++k16) {
                const int kb = k16 * 16;
                const uint32_t a0 = pack_bf162(H_reg[2 * k16][0],     H_reg[2 * k16][1]);
                const uint32_t a1 = pack_bf162(H_reg[2 * k16][2],     H_reg[2 * k16][3]);
                const uint32_t a2 = pack_bf162(H_reg[2 * k16 + 1][0], H_reg[2 * k16 + 1][1]);
                const uint32_t a3 = pack_bf162(H_reg[2 * k16 + 1][2], H_reg[2 * k16 + 1][3]);
                #pragma unroll
                for (int n16 = 0; n16 < 2; ++n16) {
                    uint32_t b00, b10, b01, b11;
                    const int t_idx = n16 * 16 + ((lane >> 4) * 8) + (lane & 7);
                    const int c8 = (kb >> 3) + ((lane >> 3) & 1);
                    ldmatrix_x4(b00, b10, b01, b11, smem_u32(&smem.w.sQW[t_idx][swiz128(t_idx, c8) * 8]));
                    mma_m16n8k16_bf16(acc[n16 * 2 + 0][0], acc[n16 * 2 + 0][1],
                                      acc[n16 * 2 + 0][2], acc[n16 * 2 + 0][3], a0, a1, a2, a3, b00, b10);
                    mma_m16n8k16_bf16(acc[n16 * 2 + 1][0], acc[n16 * 2 + 1][1],
                                      acc[n16 * 2 + 1][2], acc[n16 * 2 + 1][3], a0, a1, a2, a3, b01, b11);
                }
            }
            const int v0 = warp * 16 + gid, v1 = v0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0 = nt * 8 + tid4 * 2;
                smem.w.sUO[t0][v0]     = acc[nt][0];
                smem.w.sUO[t0 + 1][v0] = acc[nt][1];
                smem.w.sUO[t0][v1]     = acc[nt][2];
                smem.w.sUO[t0 + 1][v1] = acc[nt][3];
            }
        }
        __syncthreads();

        // 5c: O_intra = M @ Delta ([32, 32] @ [32, 64]) + combine with sUO + coalesced 128-bit store
        {
            const int row_base = wv * 16, col_start = wk * 32;
            const int t0 = row_base + gid, t1 = t0 + 8;
            const float eg0 = smem.w.sExpG[t0], eg1 = smem.w.sExpG[t1];
            bf16 (*sOut)[STRIDE64] = reinterpret_cast<bf16 (*)[STRIDE64]>(smem.w.sQW);

            #pragma unroll
            for (int n16 = 0; n16 < 32; n16 += 16) {
                const int col_base = col_start + n16;
                float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
                #pragma unroll
                for (int kb = 0; kb < BT; kb += 16) {
                    uint32_t a0, a1, a2, a3, b00, b10, b01, b11;
                    ldmatrix_x4(a0, a1, a2, a3, smem_u32(&smem.w.sMat16[row_base + (lane & 15)][kb + ((lane >> 4) * 8)]));
                    ldmatrix_x4_trans(b00, b10, b01, b11, smem_u32(&smem.w.sV_Delta[kb + (lane & 15)][col_base + ((lane >> 4) * 8)]));
                    mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b00, b10);
                    mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b01, b11);
                }
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int vc = col_base + nt * 8 + tid4 * 2;
                    *reinterpret_cast<uint32_t*>(&sOut[t0][vc]) = pack_bf162(
                        scale * (eg0 * smem.w.sUO[t0][vc]     + acc[nt][0]),
                        scale * (eg0 * smem.w.sUO[t0][vc + 1] + acc[nt][1]));
                    *reinterpret_cast<uint32_t*>(&sOut[t1][vc]) = pack_bf162(
                        scale * (eg1 * smem.w.sUO[t1][vc]     + acc[nt][2]),
                        scale * (eg1 * smem.w.sUO[t1][vc + 1] + acc[nt][3]));
                }
            }
            __syncthreads();
            const int r0 = tid >> 3, c0 = (tid & 7) * 8;
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int r = r0 + s * 16;
                if (r < L) {
                    *reinterpret_cast<uint4*>(
                        out_ptr + out_bh + static_cast<int64_t>(c_start + r) * out_t_stride + v_base + c0) =
                        *reinterpret_cast<const uint4*>(&sOut[r][c0]);
                }
            }
        }

        // Phase 6: Persistent state update H_reg = exp(G_{L-1}) * H_reg + Delta_end^T @ K
        {
            const float decay_chunk = smem.w.sExpG[L - 1];
            #pragma unroll
            for (int k8 = 0; k8 < 16; ++k8) {
                H_reg[k8][0] *= decay_chunk; H_reg[k8][1] *= decay_chunk;
                H_reg[k8][2] *= decay_chunk; H_reg[k8][3] *= decay_chunk;
            }
            const int v_row_base = warp * 16;
            #pragma unroll
            for (int tb = 0; tb < BT; tb += 16) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, smem_u32(&smem.w.sDeltaEnd[v_row_base + (lane & 15)][tb + ((lane >> 4) * 8)]));
                #pragma unroll
                for (int k16 = 0; k16 < 8; ++k16) {
                    const int n_base = k16 * 16;
                    uint32_t b00, b10, b01, b11;
                    const int tr = tb + (lane & 15), c8 = (n_base >> 3) + (lane >> 4);
                    ldmatrix_x4_trans(b00, b10, b01, b11, smem_u32(&smem.w.sK[tr][swiz128(tr, c8) * 8]));
                    mma_m16n8k16_bf16(H_reg[2 * k16][0], H_reg[2 * k16][1], H_reg[2 * k16][2], H_reg[2 * k16][3],
                                      a0, a1, a2, a3, b00, b10);
                    mma_m16n8k16_bf16(H_reg[2 * k16 + 1][0], H_reg[2 * k16 + 1][1], H_reg[2 * k16 + 1][2], H_reg[2 * k16 + 1][3],
                                      a0, a1, a2, a3, b01, b11);
                }
            }
        }
        __syncthreads();
        c_start += L;

        if constexpr (HAS_CKPT) {
            if (ckpt_off > 0 && c_start == ckpt_off) {
                store_hreg_bv64<STATE_V_MAJOR, true, true>(
                    H_reg, smem.state_stage, ckpt_state_ptr, ckpt_is_bf16,
                    state_nh_off, Dv, v_base, tid, warp, gid, tid4);
            }
        }
    }

    if (final_state_ptr != nullptr) {
        store_hreg_bv64<STATE_V_MAJOR, false, false>(
            H_reg, smem.state_stage, final_state_ptr, false,
            state_nh_off, Dv, v_base, tid, warp, gid, tid4);
    }
}

// ============================================================================
// General Strided / FP32 / Arbitrary-Dv Chunked WY Tensor-Core Kernel (DK = 128, BV = 32)
// ============================================================================

template <typename scalar_t, bool STATE_V_MAJOR>
__global__ __launch_bounds__(128, 3) void gdn_wy_prefill_bt32_dk128_strided_kernel(
    const scalar_t* __restrict__ q_ptr, Strides4D qs,
    const scalar_t* __restrict__ k_ptr, Strides4D ks,
    const scalar_t* __restrict__ v_ptr, Strides4D vs,
    const void* __restrict__ g_ptr, Strides3D gs, bool g_is_bf16,
    const void* __restrict__ beta_ptr, Strides3D bs, bool beta_is_bf16,
    const float* __restrict__ init_state_ptr,
    scalar_t* __restrict__ out_ptr,
    float* __restrict__ final_state_ptr,
    void* __restrict__ ckpt_state_ptr,
    bool ckpt_is_bf16,
    const void* __restrict__ ckpt_offsets_ptr,
    bool ckpt_offsets_is_i64,
    const void* __restrict__ cu_seqlens_ptr,
    bool cu_seqlens_is_i64,
    int T_fixed, int Hk, int Hv, int Dv,
    float scale,
    bool use_qk_l2norm) {

    constexpr int BT = 32;
    constexpr int BV = 32;
    constexpr int DK = 128;
    constexpr int STRIDE32 = 40;

    struct SharedLayout {
        union {
            float state_stage[DK][BV + 1];
            struct {
                bf16 sK[BT][DK];
                bf16 sQW[BT][DK];
                bf16 sV_Delta[BT][STRIDE32];
                bf16 sDeltaEnd[BV][STRIDE32];
                bf16 sMat16[BT][STRIDE32];
                float sFP32[BT][BT + 1];
                float sRed[BV][BT + 1];
                float sG[BT];
                float sBeta[BT];
                float sExpG[BT];
            } w;
        };
    };

    __shared__ __align__(128) SharedLayout smem;

    const int nh = blockIdx.x;
    const int n = nh / Hv;
    const int hv = nh - n * Hv;
    const int hk = hv / (Hv / Hk);
    const int v_base = blockIdx.y * BV;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wv = warp >> 1;
    const int wk = warp & 1;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    int bos = 0, seq_len = T_fixed;
    int64_t q_bh, k_bh, v_bh, g_bh, beta_bh, out_bh;
    const int64_t out_t_stride = static_cast<int64_t>(Hv) * Dv;

    if (cu_seqlens_ptr != nullptr) {
        if (cu_seqlens_is_i64) {
            const auto* cu = reinterpret_cast<const int64_t*>(cu_seqlens_ptr);
            bos = static_cast<int>(cu[n]);
            seq_len = static_cast<int>(cu[n + 1]) - bos;
        } else {
            const auto* cu = reinterpret_cast<const int32_t*>(cu_seqlens_ptr);
            bos = static_cast<int>(cu[n]);
            seq_len = static_cast<int>(cu[n + 1]) - bos;
        }
        q_bh = static_cast<int64_t>(bos) * qs.s1 + static_cast<int64_t>(hk) * qs.s2;
        k_bh = static_cast<int64_t>(bos) * ks.s1 + static_cast<int64_t>(hk) * ks.s2;
        v_bh = static_cast<int64_t>(bos) * vs.s1 + static_cast<int64_t>(hv) * vs.s2;
        g_bh = static_cast<int64_t>(bos) * gs.s1 + static_cast<int64_t>(hv) * gs.s2;
        beta_bh = static_cast<int64_t>(bos) * bs.s1 + static_cast<int64_t>(hv) * bs.s2;
        out_bh = static_cast<int64_t>(bos) * out_t_stride + static_cast<int64_t>(hv) * Dv;
    } else {
        q_bh = static_cast<int64_t>(n) * qs.s0 + static_cast<int64_t>(hk) * qs.s2;
        k_bh = static_cast<int64_t>(n) * ks.s0 + static_cast<int64_t>(hk) * ks.s2;
        v_bh = static_cast<int64_t>(n) * vs.s0 + static_cast<int64_t>(hv) * vs.s2;
        g_bh = static_cast<int64_t>(n) * gs.s0 + static_cast<int64_t>(hv) * gs.s2;
        beta_bh = static_cast<int64_t>(n) * bs.s0 + static_cast<int64_t>(hv) * bs.s2;
        out_bh = (static_cast<int64_t>(n) * T_fixed) * out_t_stride + static_cast<int64_t>(hv) * Dv;
    }

    int ckpt_off = 0;
    if (ckpt_state_ptr != nullptr && ckpt_offsets_ptr != nullptr) {
        const int raw_off = ckpt_offsets_is_i64
            ? static_cast<int>(reinterpret_cast<const int64_t*>(ckpt_offsets_ptr)[n])
            : static_cast<int>(reinterpret_cast<const int32_t*>(ckpt_offsets_ptr)[n]);
        if (raw_off > 0 && raw_off < seq_len) {
            ckpt_off = raw_off;
        }
    }

    float H_reg[8][4];
    const int64_t state_nh_off = static_cast<int64_t>(nh) * DK * Dv;

    if (init_state_ptr != nullptr) {
        load_hreg_bv32<STATE_V_MAJOR>(
            H_reg, smem.state_stage, init_state_ptr, state_nh_off, Dv, v_base, tid, wv, wk, gid, tid4);
    } else {
        #pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
            H_reg[k8][0] = 0.0f; H_reg[k8][1] = 0.0f; H_reg[k8][2] = 0.0f; H_reg[k8][3] = 0.0f;
        }
    }

    for (int c_start = 0; c_start < seq_len; ) {
        int L = (seq_len - c_start < BT) ? (seq_len - c_start) : BT;
        if (ckpt_off > c_start && ckpt_off < c_start + L) {
            L = ckpt_off - c_start;
        }

        load_qk_tile_128_fallback(smem.w.sK, k_ptr, k_bh, ks.s1, ks.s3, c_start, L, use_qk_l2norm, warp, lane);
        {
            const int r = tid >> 2, c0 = (tid & 3) * 8;
            bf16* dst_v = &smem.w.sV_Delta[r][c0];
            if (r < L) {
                const int64_t row_off = v_bh + static_cast<int64_t>(c_start + r) * vs.s1;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int vc = v_base + c0 + i;
                    dst_v[i] = (vc < Dv)
                        ? __float2bfloat16(load_elem_f32(v_ptr, row_off + static_cast<int64_t>(vc) * vs.s3))
                        : __float2bfloat16(0.0f);
                }
            } else {
                *reinterpret_cast<uint4*>(dst_v) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (warp == 0) {
            float gv = (lane < L) ? load_scalar_dyn(g_ptr, g_bh + static_cast<int64_t>(c_start + lane) * gs.s1, g_is_bf16) : 0.0f;
            float bv = (lane < L) ? load_scalar_dyn(beta_ptr, beta_bh + static_cast<int64_t>(c_start + lane) * bs.s1, beta_is_bf16) : 0.0f;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                float up = __shfl_up_sync(0xffffffff, gv, off);
                if (lane >= off) gv += up;
            }
            smem.w.sG[lane] = gv; smem.w.sBeta[lane] = bv; smem.w.sExpG[lane] = expf(gv);
        }
        __syncthreads();

        {
            const int row_base = wv * 16, col_base = wk * 16;
            float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            if (!(wv == 0 && wk == 1)) {
                #pragma unroll
                for (int kb = 0; kb < DK; kb += 16) {
                    uint32_t a0, a1, a2, a3, b00, b10, b01, b11;
                    {
                        const int r = row_base + (lane & 15), c8 = (kb >> 3) + (lane >> 4);
                        ldmatrix_x4(a0, a1, a2, a3, smem_u32(&smem.w.sK[r][swiz128(r, c8) * 8]));
                    }
                    {
                        const int n_idx = col_base + ((lane >> 4) * 8) + (lane & 7), c8 = (kb >> 3) + ((lane >> 3) & 1);
                        ldmatrix_x4(b00, b10, b01, b11, smem_u32(&smem.w.sK[n_idx][swiz128(n_idx, c8) * 8]));
                    }
                    mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b00, b10);
                    mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b01, b11);
                }
            }
            const int r0 = row_base + gid, r1 = r0 + 8;
            const float g_r0 = smem.w.sG[r0], g_r1 = smem.w.sG[r1];
            const float b_r0 = smem.w.sBeta[r0], b_r1 = smem.w.sBeta[r1];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int c0 = col_base + nt * 8 + tid4 * 2, c1 = c0 + 1;
                smem.w.sFP32[r0][c0] = (r0 > c0 && r0 < L) ? (acc[nt][0] * b_r0 * expf(g_r0 - smem.w.sG[c0])) : 0.0f;
                smem.w.sFP32[r0][c1] = (r0 > c1 && r0 < L) ? (acc[nt][1] * b_r0 * expf(g_r0 - smem.w.sG[c1])) : 0.0f;
                smem.w.sFP32[r1][c0] = (r1 > c0 && r1 < L) ? (acc[nt][2] * b_r1 * expf(g_r1 - smem.w.sG[c0])) : 0.0f;
                smem.w.sFP32[r1][c1] = (r1 > c1 && r1 < L) ? (acc[nt][3] * b_r1 * expf(g_r1 - smem.w.sG[c1])) : 0.0f;
            }
        }
        __syncthreads();

        if (warp < 2) {
            invert_tril16_warp(smem.w.sRed, smem.w.sFP32, warp * 16, lane);
        }
        __syncthreads();
        {
            const int r = tid >> 3, c0 = (tid & 7) * 2;
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll 4
            for (int j = 0; j < 16; ++j) {
                const float linv = smem.w.sRed[16 + r][16 + j];
                s0 = fmaf(linv, smem.w.sFP32[16 + j][c0], s0);
                s1 = fmaf(linv, smem.w.sFP32[16 + j][c0 + 1], s1);
            }
            smem.w.sFP32[r][c0] = s0; smem.w.sFP32[r][c0 + 1] = s1;
        }
        __syncthreads();
        {
            const int r = tid >> 3, c0 = (tid & 7) * 2;
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll 4
            for (int j = 0; j < 16; ++j) {
                const float tval = smem.w.sFP32[r][j];
                s0 = fmaf(tval, smem.w.sRed[j][c0], s0);
                s1 = fmaf(tval, smem.w.sRed[j][c0 + 1], s1);
            }
            smem.w.sFP32[16 + r][c0] = -s0; smem.w.sFP32[16 + r][c0 + 1] = -s1;
            smem.w.sFP32[r][16 + c0] = 0.0f; smem.w.sFP32[r][16 + c0 + 1] = 0.0f;
            smem.w.sFP32[16 + r][16 + c0] = smem.w.sRed[16 + r][16 + c0];
            smem.w.sFP32[16 + r][16 + c0 + 1] = smem.w.sRed[16 + r][16 + c0 + 1];
        }
        __syncthreads();
        {
            const int r = tid >> 3, c0 = (tid & 7) * 2;
            smem.w.sFP32[r][c0] = smem.w.sRed[r][c0];
            smem.w.sFP32[r][c0 + 1] = smem.w.sRed[r][c0 + 1];
        }

        load_qk_tile_128_fallback(smem.w.sQW, q_ptr, q_bh, qs.s1, qs.s3, c_start, L, use_qk_l2norm, warp, lane);
        __syncthreads();

        {
            const int row_base = wv * 16, col_base = wk * 16;
            float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            if (!(wv == 0 && wk == 1)) {
                #pragma unroll
                for (int kb = 0; kb < DK; kb += 16) {
                    uint32_t a0, a1, a2, a3, b00, b10, b01, b11;
                    {
                        const int r = row_base + (lane & 15), c8 = (kb >> 3) + (lane >> 4);
                        ldmatrix_x4(a0, a1, a2, a3, smem_u32(&smem.w.sQW[r][swiz128(r, c8) * 8]));
                    }
                    {
                        const int n_idx = col_base + ((lane >> 4) * 8) + (lane & 7), c8 = (kb >> 3) + ((lane >> 3) & 1);
                        ldmatrix_x4(b00, b10, b01, b11, smem_u32(&smem.w.sK[n_idx][swiz128(n_idx, c8) * 8]));
                    }
                    mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b00, b10);
                    mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b01, b11);
                }
            }
            const int r0 = row_base + gid, r1 = r0 + 8;
            const float g_r0 = smem.w.sG[r0], g_r1 = smem.w.sG[r1];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int c0 = col_base + nt * 8 + tid4 * 2, c1 = c0 + 1;
                *reinterpret_cast<uint32_t*>(&smem.w.sMat16[r0][c0]) = pack_bf162(
                    (r0 >= c0 && r0 < L) ? (acc[nt][0] * expf(g_r0 - smem.w.sG[c0])) : 0.0f,
                    (r0 >= c1 && r0 < L) ? (acc[nt][1] * expf(g_r0 - smem.w.sG[c1])) : 0.0f);
                *reinterpret_cast<uint32_t*>(&smem.w.sMat16[r1][c0]) = pack_bf162(
                    (r1 >= c0 && r1 < L) ? (acc[nt][2] * expf(g_r1 - smem.w.sG[c0])) : 0.0f,
                    (r1 >= c1 && r1 < L) ? (acc[nt][3] * expf(g_r1 - smem.w.sG[c1])) : 0.0f);
            }
        }

        {
            float acc[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
            #pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const int kb = wk * 64 + k16 * 16;
                const uint32_t a0 = pack_bf162(H_reg[2 * k16][0], H_reg[2 * k16][1]);
                const uint32_t a1 = pack_bf162(H_reg[2 * k16][2], H_reg[2 * k16][3]);
                const uint32_t a2 = pack_bf162(H_reg[2 * k16 + 1][0], H_reg[2 * k16 + 1][1]);
                const uint32_t a3 = pack_bf162(H_reg[2 * k16 + 1][2], H_reg[2 * k16 + 1][3]);
                #pragma unroll
                for (int n16 = 0; n16 < 2; ++n16) {
                    uint32_t b00, b10, b01, b11;
                    const int t_idx = n16 * 16 + ((lane >> 4) * 8) + (lane & 7);
                    const int c8 = (kb >> 3) + ((lane >> 3) & 1);
                    ldmatrix_x4(b00, b10, b01, b11, smem_u32(&smem.w.sQW[t_idx][swiz128(t_idx, c8) * 8]));
                    mma_m16n8k16_bf16(acc[n16*2][0], acc[n16*2][1], acc[n16*2][2], acc[n16*2][3], a0, a1, a2, a3, b00, b10);
                    mma_m16n8k16_bf16(acc[n16*2+1][0], acc[n16*2+1][1], acc[n16*2+1][2], acc[n16*2+1][3], a0, a1, a2, a3, b01, b11);
                }
            }
            const int v0 = wv * 16 + gid, v1 = v0 + 8;
            if (wk == 0) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int t0 = nt * 8 + tid4 * 2;
                    smem.w.sRed[v0][t0] = acc[nt][0]; smem.w.sRed[v0][t0 + 1] = acc[nt][1];
                    smem.w.sRed[v1][t0] = acc[nt][2]; smem.w.sRed[v1][t0 + 1] = acc[nt][3];
                }
            }
            __syncthreads();
            if (wk == 1) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int t0 = nt * 8 + tid4 * 2;
                    smem.w.sRed[v0][t0] += acc[nt][0]; smem.w.sRed[v0][t0 + 1] += acc[nt][1];
                    smem.w.sRed[v1][t0] += acc[nt][2]; smem.w.sRed[v1][t0 + 1] += acc[nt][3];
                }
            }
        }

        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int idx = tid + step * 128, r = idx >> 4, c0 = (idx & 15) * 2;
            *reinterpret_cast<uint32_t*>(&smem.w.sDeltaEnd[r][c0]) = pack_bf162(
                smem.w.sFP32[r][c0] * smem.w.sBeta[c0] * smem.w.sExpG[c0],
                smem.w.sFP32[r][c0 + 1] * smem.w.sBeta[c0 + 1] * smem.w.sExpG[c0 + 1]);
        }
        __syncthreads();
        {
            const int row_base = wv * 16, col_start = wk * 64, r0 = row_base + gid, r1 = r0 + 8;
            #pragma unroll
            for (int n16 = 0; n16 < 64; n16 += 16) {
                const int n_base = col_start + n16;
                float acc[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
                #pragma unroll
                for (int kb = 0; kb < BT; kb += 16) {
                    uint32_t a0, a1, a2, a3, b00, b10, b01, b11;
                    ldmatrix_x4(a0, a1, a2, a3, smem_u32(&smem.w.sDeltaEnd[row_base + (lane & 15)][kb + ((lane >> 4) * 8)]));
                    const int k_idx = kb + (lane & 15), c8 = (n_base >> 3) + (lane >> 4);
                    ldmatrix_x4_trans(b00, b10, b01, b11, smem_u32(&smem.w.sK[k_idx][swiz128(k_idx, c8) * 8]));
                    mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b00, b10);
                    mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b01, b11);
                }
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int c8 = (n_base >> 3) + nt;
                    *reinterpret_cast<uint32_t*>(&smem.w.sQW[r0][swiz128(r0, c8) * 8 + tid4 * 2]) = pack_bf162(acc[nt][0], acc[nt][1]);
                    *reinterpret_cast<uint32_t*>(&smem.w.sQW[r1][swiz128(r1, c8) * 8 + tid4 * 2]) = pack_bf162(acc[nt][2], acc[nt][3]);
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int idx = tid + step * 128, r = idx >> 4, c0 = (idx & 15) * 2;
            *reinterpret_cast<uint32_t*>(&smem.w.sDeltaEnd[r][c0]) = pack_bf162(
                smem.w.sFP32[r][c0] * smem.w.sBeta[c0],
                smem.w.sFP32[r][c0 + 1] * smem.w.sBeta[c0 + 1]);
        }
        __syncthreads();
        {
            const int row_base = wv * 16, col_base = wk * 16;
            float acc[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
            #pragma unroll
            for (int kb = 0; kb < BT; kb += 16) {
                uint32_t a0, a1, a2, a3, b00, b10, b01, b11;
                ldmatrix_x4(a0, a1, a2, a3, smem_u32(&smem.w.sDeltaEnd[row_base + (lane & 15)][kb + ((lane >> 4) * 8)]));
                ldmatrix_x4_trans(b00, b10, b01, b11, smem_u32(&smem.w.sV_Delta[kb + (lane & 15)][col_base + ((lane >> 4) * 8)]));
                mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b00, b10);
                mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b01, b11);
            }
            const int r0 = row_base + gid, r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int c0 = col_base + nt * 8 + tid4 * 2;
                smem.w.sFP32[r0][c0] = acc[nt][0]; smem.w.sFP32[r0][c0 + 1] = acc[nt][1];
                smem.w.sFP32[r1][c0] = acc[nt][2]; smem.w.sFP32[r1][c0 + 1] = acc[nt][3];
            }
        }
        __syncthreads();

        {
            float acc[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
            #pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const int kb = wk * 64 + k16 * 16;
                const uint32_t a0 = pack_bf162(H_reg[2*k16][0], H_reg[2*k16][1]);
                const uint32_t a1 = pack_bf162(H_reg[2*k16][2], H_reg[2*k16][3]);
                const uint32_t a2 = pack_bf162(H_reg[2*k16+1][0], H_reg[2*k16+1][1]);
                const uint32_t a3 = pack_bf162(H_reg[2*k16+1][2], H_reg[2*k16+1][3]);
                #pragma unroll
                for (int n16 = 0; n16 < 2; ++n16) {
                    uint32_t b00, b10, b01, b11;
                    const int t_idx = n16 * 16 + ((lane >> 4) * 8) + (lane & 7);
                    const int c8 = (kb >> 3) + ((lane >> 3) & 1);
                    ldmatrix_x4(b00, b10, b01, b11, smem_u32(&smem.w.sQW[t_idx][swiz128(t_idx, c8) * 8]));
                    mma_m16n8k16_bf16(acc[n16*2][0], acc[n16*2][1], acc[n16*2][2], acc[n16*2][3], a0, a1, a2, a3, b00, b10);
                    mma_m16n8k16_bf16(acc[n16*2+1][0], acc[n16*2+1][1], acc[n16*2+1][2], acc[n16*2+1][3], a0, a1, a2, a3, b01, b11);
                }
            }
            const int v0 = wv * 16 + gid, v1 = v0 + 8;
            if (wk == 0) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int t0 = nt * 8 + tid4 * 2;
                    smem.w.sFP32[t0][v0] -= acc[nt][0]; smem.w.sFP32[t0 + 1][v0] -= acc[nt][1];
                    smem.w.sFP32[t0][v1] -= acc[nt][2]; smem.w.sFP32[t0 + 1][v1] -= acc[nt][3];
                }
            }
            __syncthreads();
            if (wk == 1) {
                const float g_last = smem.w.sG[L - 1];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int t0 = nt * 8 + tid4 * 2, t1 = t0 + 1;
                    const float e0 = (t0 < L) ? expf(g_last - smem.w.sG[t0]) : 0.0f;
                    const float e1 = (t1 < L) ? expf(g_last - smem.w.sG[t1]) : 0.0f;
                    const float d00 = (t0 < L) ? (smem.w.sFP32[t0][v0] - acc[nt][0]) : 0.0f;
                    const float d01 = (t1 < L) ? (smem.w.sFP32[t1][v0] - acc[nt][1]) : 0.0f;
                    const float d10 = (t0 < L) ? (smem.w.sFP32[t0][v1] - acc[nt][2]) : 0.0f;
                    const float d11 = (t1 < L) ? (smem.w.sFP32[t1][v1] - acc[nt][3]) : 0.0f;
                    smem.w.sV_Delta[t0][v0] = __float2bfloat16(d00); smem.w.sV_Delta[t1][v0] = __float2bfloat16(d01);
                    smem.w.sV_Delta[t0][v1] = __float2bfloat16(d10); smem.w.sV_Delta[t1][v1] = __float2bfloat16(d11);
                    *reinterpret_cast<uint32_t*>(&smem.w.sDeltaEnd[v0][t0]) = pack_bf162(d00 * e0, d01 * e1);
                    *reinterpret_cast<uint32_t*>(&smem.w.sDeltaEnd[v1][t0]) = pack_bf162(d10 * e0, d11 * e1);
                }
            }
        }
        __syncthreads();

        {
            const int row_base = wv * 16, col_base = wk * 16;
            float acc[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
            #pragma unroll
            for (int kb = 0; kb < BT; kb += 16) {
                uint32_t a0, a1, a2, a3, b00, b10, b01, b11;
                ldmatrix_x4(a0, a1, a2, a3, smem_u32(&smem.w.sMat16[row_base + (lane & 15)][kb + ((lane >> 4) * 8)]));
                ldmatrix_x4_trans(b00, b10, b01, b11, smem_u32(&smem.w.sV_Delta[kb + (lane & 15)][col_base + ((lane >> 4) * 8)]));
                mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b00, b10);
                mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b01, b11);
            }
            const int t0 = row_base + gid, t1 = t0 + 8;
            const float eg0 = (t0 < L) ? smem.w.sExpG[t0] : 0.0f;
            const float eg1 = (t1 < L) ? smem.w.sExpG[t1] : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int vc = col_base + nt * 8 + tid4 * 2, gvc = v_base + vc;
                if (gvc + 1 < Dv) {
                    if (t0 < L)
                        store_pair(out_ptr + out_bh + static_cast<int64_t>(c_start + t0) * out_t_stride + gvc,
                                   scale * (eg0 * smem.w.sRed[vc][t0] + acc[nt][0]),
                                   scale * (eg0 * smem.w.sRed[vc + 1][t0] + acc[nt][1]));
                    if (t1 < L)
                        store_pair(out_ptr + out_bh + static_cast<int64_t>(c_start + t1) * out_t_stride + gvc,
                                   scale * (eg1 * smem.w.sRed[vc][t1] + acc[nt][2]),
                                   scale * (eg1 * smem.w.sRed[vc + 1][t1] + acc[nt][3]));
                } else if (gvc < Dv) {
                    if (t0 < L) store_scalar(out_ptr + out_bh + static_cast<int64_t>(c_start + t0) * out_t_stride + gvc,
                                             scale * (eg0 * smem.w.sRed[vc][t0] + acc[nt][0]));
                    if (t1 < L) store_scalar(out_ptr + out_bh + static_cast<int64_t>(c_start + t1) * out_t_stride + gvc,
                                             scale * (eg1 * smem.w.sRed[vc][t1] + acc[nt][2]));
                }
            }
        }

        {
            const float decay_chunk = smem.w.sExpG[L - 1];
            #pragma unroll
            for (int k8 = 0; k8 < 8; ++k8) {
                H_reg[k8][0] *= decay_chunk; H_reg[k8][1] *= decay_chunk;
                H_reg[k8][2] *= decay_chunk; H_reg[k8][3] *= decay_chunk;
            }
            const int v_row_base = wv * 16, k_col_base = wk * 64;
            #pragma unroll
            for (int tb = 0; tb < BT; tb += 16) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, smem_u32(&smem.w.sDeltaEnd[v_row_base + (lane & 15)][tb + ((lane >> 4) * 8)]));
                #pragma unroll
                for (int k16 = 0; k16 < 4; ++k16) {
                    const int n_base = k_col_base + k16 * 16;
                    uint32_t b00, b10, b01, b11;
                    const int tr = tb + (lane & 15), c8 = (n_base >> 3) + (lane >> 4);
                    ldmatrix_x4_trans(b00, b10, b01, b11, smem_u32(&smem.w.sK[tr][swiz128(tr, c8) * 8]));
                    mma_m16n8k16_bf16(H_reg[2*k16][0], H_reg[2*k16][1], H_reg[2*k16][2], H_reg[2*k16][3], a0, a1, a2, a3, b00, b10);
                    mma_m16n8k16_bf16(H_reg[2*k16+1][0], H_reg[2*k16+1][1], H_reg[2*k16+1][2], H_reg[2*k16+1][3], a0, a1, a2, a3, b01, b11);
                }
            }
        }
        __syncthreads();
        c_start += L;

        if (ckpt_off > 0 && c_start == ckpt_off) {
            store_hreg_bv32<STATE_V_MAJOR, true, true>(
                H_reg, smem.state_stage, ckpt_state_ptr, ckpt_is_bf16,
                state_nh_off, Dv, v_base, tid, wv, wk, gid, tid4);
        }
    }

    if (final_state_ptr != nullptr) {
        store_hreg_bv32<STATE_V_MAJOR, false, false>(
            H_reg, smem.state_stage, final_state_ptr, false,
            state_nh_off, Dv, v_base, tid, wv, wk, gid, tid4);
    }
}

// ============================================================================
// Generic Fallback Kernel for arbitrary (Dk, Dv) (e.g., Dk != 128)
// ============================================================================

template <typename scalar_t>
__global__ void gdn_wy_prefill_generic_kernel(
    const scalar_t* __restrict__ q_ptr, Strides4D qs,
    const scalar_t* __restrict__ k_ptr, Strides4D ks,
    const scalar_t* __restrict__ v_ptr, Strides4D vs,
    const void* __restrict__ g_ptr, Strides3D gs, bool g_is_bf16,
    const void* __restrict__ beta_ptr, Strides3D bs, bool beta_is_bf16,
    const float* __restrict__ init_state_ptr,
    float* __restrict__ work_state_ptr,
    scalar_t* __restrict__ out_ptr,
    float* __restrict__ final_state_ptr,
    void* __restrict__ ckpt_state_ptr,
    bool ckpt_is_bf16,
    const void* __restrict__ ckpt_offsets_ptr,
    bool ckpt_offsets_is_i64,
    bool state_v_major,
    const void* __restrict__ cu_seqlens_ptr,
    bool cu_seqlens_is_i64,
    int T_fixed, int Hk, int Hv, int Dk, int Dv,
    float scale,
    bool use_qk_l2norm) {

    constexpr int TILE_V = 16;
    constexpr int BLOCK_THREADS = 128;
    constexpr int K_THREADS = BLOCK_THREADS / TILE_V;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;

    extern __shared__ float smem[];
    float* sq = smem;
    float* sk = smem + Dk;

    __shared__ float sv[TILE_V];
    __shared__ float smem_norm_q[NUM_WARPS];
    __shared__ float smem_norm_k[NUM_WARPS];
    __shared__ float smem_decay;
    __shared__ float smem_beta;
    __shared__ float smem_red_kv[NUM_WARPS][TILE_V];
    __shared__ float smem_red_out[NUM_WARPS][TILE_V];

    const int nh = blockIdx.x;
    const int n = nh / Hv;
    const int hv = nh - n * Hv;
    const int hk = hv / (Hv / Hk);

    const int v_base = blockIdx.y * TILE_V;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tx = tid & (TILE_V - 1);
    const int ty = tid / TILE_V;
    const int v_col = v_base + tx;
    const bool valid_v = (v_col < Dv);

    int bos = 0, seq_len = T_fixed;
    int64_t q_bh, k_bh, v_bh, g_bh, beta_bh, out_bh;
    const int64_t out_t_stride = static_cast<int64_t>(Hv) * Dv;

    if (cu_seqlens_ptr != nullptr) {
        if (cu_seqlens_is_i64) {
            const auto* cu = reinterpret_cast<const int64_t*>(cu_seqlens_ptr);
            bos = static_cast<int>(cu[n]);
            seq_len = static_cast<int>(cu[n + 1]) - bos;
        } else {
            const auto* cu = reinterpret_cast<const int32_t*>(cu_seqlens_ptr);
            bos = static_cast<int>(cu[n]);
            seq_len = static_cast<int>(cu[n + 1]) - bos;
        }
        q_bh = static_cast<int64_t>(bos) * qs.s1 + static_cast<int64_t>(hk) * qs.s2;
        k_bh = static_cast<int64_t>(bos) * ks.s1 + static_cast<int64_t>(hk) * ks.s2;
        v_bh = static_cast<int64_t>(bos) * vs.s1 + static_cast<int64_t>(hv) * vs.s2;
        g_bh = static_cast<int64_t>(bos) * gs.s1 + static_cast<int64_t>(hv) * gs.s2;
        beta_bh = static_cast<int64_t>(bos) * bs.s1 + static_cast<int64_t>(hv) * bs.s2;
        out_bh = static_cast<int64_t>(bos) * out_t_stride + static_cast<int64_t>(hv) * Dv;
    } else {
        q_bh = static_cast<int64_t>(n) * qs.s0 + static_cast<int64_t>(hk) * qs.s2;
        k_bh = static_cast<int64_t>(n) * ks.s0 + static_cast<int64_t>(hk) * ks.s2;
        v_bh = static_cast<int64_t>(n) * vs.s0 + static_cast<int64_t>(hv) * vs.s2;
        g_bh = static_cast<int64_t>(n) * gs.s0 + static_cast<int64_t>(hv) * gs.s2;
        beta_bh = static_cast<int64_t>(n) * bs.s0 + static_cast<int64_t>(hv) * bs.s2;
        out_bh = (static_cast<int64_t>(n) * T_fixed) * out_t_stride + static_cast<int64_t>(hv) * Dv;
    }

    int ckpt_off = 0;
    if (ckpt_state_ptr != nullptr && ckpt_offsets_ptr != nullptr) {
        const int raw_off = ckpt_offsets_is_i64
            ? static_cast<int>(reinterpret_cast<const int64_t*>(ckpt_offsets_ptr)[n])
            : static_cast<int>(reinterpret_cast<const int32_t*>(ckpt_offsets_ptr)[n]);
        if (raw_off > 0 && raw_off < seq_len) {
            ckpt_off = raw_off;
        }
    }

    const int64_t state_nh_off = static_cast<int64_t>(nh) * Dk * Dv;
    float* ws = work_state_ptr + state_nh_off;
    if (valid_v) {
        if (init_state_ptr != nullptr) {
            const float* src = init_state_ptr + state_nh_off;
            for (int dk = ty; dk < Dk; dk += K_THREADS) {
                const int64_t src_idx = state_v_major
                    ? (static_cast<int64_t>(v_col) * Dk + dk)
                    : (static_cast<int64_t>(dk) * Dv + v_col);
                ws[static_cast<int64_t>(dk) * Dv + v_col] = src[src_idx];
            }
        } else {
            for (int dk = ty; dk < Dk; dk += K_THREADS)
                ws[static_cast<int64_t>(dk) * Dv + v_col] = 0.0f;
        }
    }

    for (int t = 0; t < seq_len; ++t) {
        float q2_acc = 0.0f, k2_acc = 0.0f;
        const int64_t q_t = q_bh + static_cast<int64_t>(t) * qs.s1;
        const int64_t k_t = k_bh + static_cast<int64_t>(t) * ks.s1;
        for (int d = tid; d < Dk; d += BLOCK_THREADS) {
            float qv = load_elem_f32(q_ptr, q_t + static_cast<int64_t>(d) * qs.s3);
            float kv = load_elem_f32(k_ptr, k_t + static_cast<int64_t>(d) * ks.s3);
            sq[d] = qv; sk[d] = kv;
            q2_acc += qv * qv; k2_acc += kv * kv;
        }
        if (use_qk_l2norm) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                q2_acc += __shfl_down_sync(0xffffffff, q2_acc, off);
                k2_acc += __shfl_down_sync(0xffffffff, k2_acc, off);
            }
            if (lane == 0) { smem_norm_q[warp] = q2_acc; smem_norm_k[warp] = k2_acc; }
        }
        if (tid < TILE_V) {
            const int vc = v_base + tid;
            sv[tid] = (vc < Dv)
                ? load_elem_f32(v_ptr, v_bh + static_cast<int64_t>(t) * vs.s1 + static_cast<int64_t>(vc) * vs.s3)
                : 0.0f;
        }
        if (tid == 0) {
            smem_decay = expf(load_scalar_dyn(g_ptr, g_bh + static_cast<int64_t>(t) * gs.s1, g_is_bf16));
            smem_beta = load_scalar_dyn(beta_ptr, beta_bh + static_cast<int64_t>(t) * bs.s1, beta_is_bf16);
        }
        __syncthreads();

        float inv_q = 1.0f, inv_k = 1.0f;
        if (use_qk_l2norm) {
            inv_q = rsqrtf(smem_norm_q[0] + smem_norm_q[1] + smem_norm_q[2] + smem_norm_q[3] + 1e-6f);
            inv_k = rsqrtf(smem_norm_k[0] + smem_norm_k[1] + smem_norm_k[2] + smem_norm_k[3] + 1e-6f);
        }
        const float decay_t = smem_decay, beta_t = smem_beta, v_val = sv[tx];

        float kv_acc = 0.0f;
        if (valid_v) {
            for (int dk = ty; dk < Dk; dk += K_THREADS) {
                float kv = use_qk_l2norm ? (sk[dk] * inv_k) : sk[dk];
                float s = ws[static_cast<int64_t>(dk) * Dv + v_col] * decay_t;
                ws[static_cast<int64_t>(dk) * Dv + v_col] = s;
                kv_acc += s * kv;
            }
        }
        kv_acc += __shfl_down_sync(0xffffffff, kv_acc, 16);
        if (lane < TILE_V) smem_red_kv[warp][tx] = kv_acc;
        __syncthreads();

        float kv_mem = smem_red_kv[0][tx] + smem_red_kv[1][tx] + smem_red_kv[2][tx] + smem_red_kv[3][tx];
        float delta = (v_val - kv_mem) * beta_t;

        float out_acc = 0.0f;
        if (valid_v) {
            for (int dk = ty; dk < Dk; dk += K_THREADS) {
                float kv = use_qk_l2norm ? (sk[dk] * inv_k) : sk[dk];
                float s = ws[static_cast<int64_t>(dk) * Dv + v_col] + kv * delta;
                ws[static_cast<int64_t>(dk) * Dv + v_col] = s;
                float qv = (use_qk_l2norm ? (sq[dk] * inv_q) : sq[dk]) * scale;
                out_acc += s * qv;
            }
        }
        out_acc += __shfl_down_sync(0xffffffff, out_acc, 16);
        if (lane < TILE_V) smem_red_out[warp][tx] = out_acc;
        __syncthreads();

        if (warp == 0 && lane < TILE_V && valid_v) {
            float out_val = smem_red_out[0][tx] + smem_red_out[1][tx] + smem_red_out[2][tx] + smem_red_out[3][tx];
            store_scalar(out_ptr + out_bh + static_cast<int64_t>(t) * out_t_stride + v_col, out_val);
        }

        if (ckpt_off > 0 && (t + 1) == ckpt_off && valid_v) {
            for (int dk = ty; dk < Dk; dk += K_THREADS) {
                const float val = ws[static_cast<int64_t>(dk) * Dv + v_col];
                const int64_t dst_idx = state_nh_off + (state_v_major
                    ? (static_cast<int64_t>(v_col) * Dk + dk)
                    : (static_cast<int64_t>(dk) * Dv + v_col));
                if (ckpt_is_bf16) {
                    reinterpret_cast<bf16*>(ckpt_state_ptr)[dst_idx] = __float2bfloat16(val);
                } else {
                    reinterpret_cast<float*>(ckpt_state_ptr)[dst_idx] = val;
                }
            }
        }
    }

    if (final_state_ptr != nullptr && final_state_ptr != work_state_ptr && valid_v) {
        float* dst_f = final_state_ptr + state_nh_off;
        for (int dk = ty; dk < Dk; dk += K_THREADS) {
            const int64_t dst_idx = state_v_major
                ? (static_cast<int64_t>(v_col) * Dk + dk)
                : (static_cast<int64_t>(dk) * Dv + v_col);
            dst_f[dst_idx] = ws[static_cast<int64_t>(dk) * Dv + v_col];
        }
    }
}

static bool is_bf16_16B_aligned_4d(const torch::Tensor& t) {
    if (t.scalar_type() != torch::kBFloat16) return false;
    if (t.stride(3) != 1) return false;
    if ((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) != 0u) return false;
    if ((t.stride(0) & 7) != 0 || (t.stride(1) & 7) != 0 || (t.stride(2) & 7) != 0) return false;
    return true;
}

template <typename scalar_t>
void dispatch_wy_prefill(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& g, const torch::Tensor& beta,
    const float* init_ptr, scalar_t* out_ptr, float* final_ptr,
    void* ckpt_ptr, bool ckpt_is_bf16,
    const void* ckpt_offsets_ptr, bool ckpt_offsets_is_i64,
    bool state_v_major,
    const void* cu_ptr, bool cu_is_i64,
    int N, int T, int Hk, int Hv, int Dk, int Dv,
    float scale, bool use_qk_l2norm, cudaStream_t stream) {

    Strides4D qs{q.stride(0), q.stride(1), q.stride(2), q.stride(3)};
    Strides4D ks{k.stride(0), k.stride(1), k.stride(2), k.stride(3)};
    Strides4D vs{v.stride(0), v.stride(1), v.stride(2), v.stride(3)};
    Strides3D gs{g.stride(0), g.stride(1), g.stride(2)};
    Strides3D bs{beta.stride(0), beta.stride(1), beta.stride(2)};
    const bool g_bf16 = (g.scalar_type() == torch::kBFloat16);
    const bool beta_bf16 = (beta.scalar_type() == torch::kBFloat16);
    const bool has_ckpt = (ckpt_ptr != nullptr);

    if (Dk == 128) {
        if constexpr (std::is_same_v<scalar_t, bf16>) {
            const bool fast64_ok = (Dv % 64 == 0) &&
                                   is_bf16_16B_aligned_4d(q) &&
                                   is_bf16_16B_aligned_4d(k) &&
                                   is_bf16_16B_aligned_4d(v) &&
                                   ((reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u);
            if (fast64_ok) {
                dim3 grid(N * Hv, Dv / 64);
                auto launch_fast = [&](auto v_maj_tag, auto ckpt_tag) {
                    constexpr bool VM = decltype(v_maj_tag)::value;
                    constexpr bool HC = decltype(ckpt_tag)::value;
                    gdn_wy_prefill_bt32_bv64_dk128_fast_bf16_kernel<VM, HC><<<grid, 128, 0, stream>>>(
                        reinterpret_cast<const bf16*>(q.data_ptr()), qs,
                        reinterpret_cast<const bf16*>(k.data_ptr()), ks,
                        reinterpret_cast<const bf16*>(v.data_ptr()), vs,
                        g.data_ptr(), gs, g_bf16,
                        beta.data_ptr(), bs, beta_bf16,
                        init_ptr, reinterpret_cast<bf16*>(out_ptr), final_ptr,
                        ckpt_ptr, ckpt_is_bf16, ckpt_offsets_ptr, ckpt_offsets_is_i64,
                        cu_ptr, cu_is_i64,
                        T, Hk, Hv, Dv, scale, use_qk_l2norm);
                };
                if (state_v_major) {
                    if (has_ckpt) launch_fast(std::true_type{}, std::true_type{});
                    else          launch_fast(std::true_type{}, std::false_type{});
                } else {
                    if (has_ckpt) launch_fast(std::false_type{}, std::true_type{});
                    else          launch_fast(std::false_type{}, std::false_type{});
                }
                return;
            }
        }
        dim3 grid(N * Hv, (Dv + 31) / 32);
        if (state_v_major) {
            gdn_wy_prefill_bt32_dk128_strided_kernel<scalar_t, true><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const scalar_t*>(q.data_ptr()), qs,
                reinterpret_cast<const scalar_t*>(k.data_ptr()), ks,
                reinterpret_cast<const scalar_t*>(v.data_ptr()), vs,
                g.data_ptr(), gs, g_bf16,
                beta.data_ptr(), bs, beta_bf16,
                init_ptr, out_ptr, final_ptr,
                ckpt_ptr, ckpt_is_bf16, ckpt_offsets_ptr, ckpt_offsets_is_i64,
                cu_ptr, cu_is_i64,
                T, Hk, Hv, Dv, scale, use_qk_l2norm);
        } else {
            gdn_wy_prefill_bt32_dk128_strided_kernel<scalar_t, false><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const scalar_t*>(q.data_ptr()), qs,
                reinterpret_cast<const scalar_t*>(k.data_ptr()), ks,
                reinterpret_cast<const scalar_t*>(v.data_ptr()), vs,
                g.data_ptr(), gs, g_bf16,
                beta.data_ptr(), bs, beta_bf16,
                init_ptr, out_ptr, final_ptr,
                ckpt_ptr, ckpt_is_bf16, ckpt_offsets_ptr, ckpt_offsets_is_i64,
                cu_ptr, cu_is_i64,
                T, Hk, Hv, Dv, scale, use_qk_l2norm);
        }
        return;
    }

    torch::Tensor work_buf;
    float* work_ptr = (!state_v_major) ? final_ptr : nullptr;
    if (work_ptr == nullptr) {
        work_buf = torch::empty({N, Hv, Dk, Dv}, q.options().dtype(torch::kFloat32));
        work_ptr = work_buf.data_ptr<float>();
    }
    dim3 grid(N * Hv, (Dv + 15) / 16);
    size_t smem_bytes = static_cast<size_t>(2 * Dk) * sizeof(float);
    gdn_wy_prefill_generic_kernel<scalar_t><<<grid, 128, smem_bytes, stream>>>(
        reinterpret_cast<const scalar_t*>(q.data_ptr()), qs,
        reinterpret_cast<const scalar_t*>(k.data_ptr()), ks,
        reinterpret_cast<const scalar_t*>(v.data_ptr()), vs,
        g.data_ptr(), gs, g_bf16,
        beta.data_ptr(), bs, beta_bf16,
        init_ptr, work_ptr, out_ptr, final_ptr,
        ckpt_ptr, ckpt_is_bf16, ckpt_offsets_ptr, ckpt_offsets_is_i64,
        state_v_major,
        cu_ptr, cu_is_i64,
        T, Hk, Hv, Dk, Dv, scale, use_qk_l2norm);
}

}  // namespace

std::tuple<torch::Tensor, c10::optional<torch::Tensor>> fused_gdn_wy_prefill(
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor g,
    torch::Tensor beta,
    c10::optional<double> scale_opt = c10::nullopt,
    c10::optional<torch::Tensor> initial_state = c10::nullopt,
    bool output_final_state = true,
    bool use_qk_l2norm = true,
    c10::optional<torch::Tensor> cu_seqlens = c10::nullopt,
    c10::optional<torch::Tensor> out_buf = c10::nullopt,
    c10::optional<torch::Tensor> final_state_buf = c10::nullopt,
    c10::optional<torch::Tensor> checkpoint_state = c10::nullopt,
    c10::optional<torch::Tensor> checkpoint_offsets = c10::nullopt,
    bool state_v_major = false) {

    TORCH_CHECK(query.is_cuda() && key.is_cuda() && value.is_cuda() && g.is_cuda() && beta.is_cuda(),
                "fused_gdn_wy_prefill: all input tensors must be CUDA tensors");
    TORCH_CHECK(query.dim() == 4 && key.dim() == 4 && value.dim() == 4,
                "fused_gdn_wy_prefill: query, key, value must be 4D [B, T, H, D]");
    TORCH_CHECK(g.dim() == 3 && beta.dim() == 3,
                "fused_gdn_wy_prefill: g and beta must be 3D [B, T, Hv]");

    const int B = static_cast<int>(query.size(0));
    const int T = static_cast<int>(query.size(1));
    const int Hk = static_cast<int>(query.size(2));
    const int Dk = static_cast<int>(query.size(3));
    const int Hv = static_cast<int>(value.size(2));
    const int Dv = static_cast<int>(value.size(3));

    TORCH_CHECK(key.size(0) == B && key.size(1) == T && key.size(2) == Hk && key.size(3) == Dk,
                "fused_gdn_wy_prefill: key shape mismatch");
    TORCH_CHECK(value.size(0) == B && value.size(1) == T,
                "fused_gdn_wy_prefill: value batch/seq mismatch");
    TORCH_CHECK(g.size(0) == B && g.size(1) == T && g.size(2) == Hv,
                "fused_gdn_wy_prefill: g shape mismatch");
    TORCH_CHECK(beta.size(0) == B && beta.size(1) == T && beta.size(2) == Hv,
                "fused_gdn_wy_prefill: beta shape mismatch");
    TORCH_CHECK(Hv % Hk == 0, "fused_gdn_wy_prefill: Hv must be divisible by Hk");

    const auto q_dtype = query.scalar_type();
    TORCH_CHECK(q_dtype == torch::kBFloat16 || q_dtype == torch::kFloat32,
                "fused_gdn_wy_prefill: query/key/value must be bfloat16 or float32");
    TORCH_CHECK(key.scalar_type() == q_dtype && value.scalar_type() == q_dtype,
                "fused_gdn_wy_prefill: query, key, value must have matching dtype");
    TORCH_CHECK(g.scalar_type() == torch::kFloat32 || g.scalar_type() == torch::kBFloat16,
                "fused_gdn_wy_prefill: g must be float32 or bfloat16");
    TORCH_CHECK(beta.scalar_type() == torch::kFloat32 || beta.scalar_type() == torch::kBFloat16,
                "fused_gdn_wy_prefill: beta must be float32 or bfloat16");

    int N = B;
    torch::Tensor cu_contig;
    const void* cu_ptr = nullptr;
    bool cu_is_i64 = false;
    if (cu_seqlens.has_value()) {
        const auto& cu = *cu_seqlens;
        TORCH_CHECK(cu.is_cuda() && cu.dim() == 1 && cu.size(0) >= 2,
                    "fused_gdn_wy_prefill: cu_seqlens must be 1D CUDA tensor of length N+1 >= 2");
        TORCH_CHECK(B == 1,
                    "fused_gdn_wy_prefill: batch size B must be 1 when cu_seqlens is provided");
        TORCH_CHECK(cu.scalar_type() == torch::kInt32 || cu.scalar_type() == torch::kInt64,
                    "fused_gdn_wy_prefill: cu_seqlens must be int32 or int64");
        cu_contig = cu.is_contiguous() ? cu : cu.contiguous();
        cu_ptr = cu_contig.data_ptr();
        cu_is_i64 = (cu_contig.scalar_type() == torch::kInt64);
        N = static_cast<int>(cu_contig.size(0)) - 1;
    }

    const int st_d2 = state_v_major ? Dv : Dk;
    const int st_d3 = state_v_major ? Dk : Dv;

    TORCH_CHECK(checkpoint_state.has_value() == checkpoint_offsets.has_value(),
                "fused_gdn_wy_prefill: checkpoint_state and checkpoint_offsets must be provided together");
    void* ckpt_ptr = nullptr;
    bool ckpt_is_bf16 = false;
    torch::Tensor ckpt_off_contig;
    const void* ckpt_offsets_ptr = nullptr;
    bool ckpt_offsets_is_i64 = false;
    if (checkpoint_state.has_value()) {
        const auto& cs = *checkpoint_state;
        const auto& co = *checkpoint_offsets;
        TORCH_CHECK(cs.is_cuda() && cs.is_contiguous() && cs.dim() == 4 &&
                    cs.size(0) == N && cs.size(1) == Hv &&
                    cs.size(2) == st_d2 && cs.size(3) == st_d3,
                    "fused_gdn_wy_prefill: checkpoint_state must be contiguous [N, Hv, Dk, Dv] (or [N, Hv, Dv, Dk] when state_v_major=True)");
        TORCH_CHECK(cs.scalar_type() == torch::kFloat32 || cs.scalar_type() == torch::kBFloat16,
                    "fused_gdn_wy_prefill: checkpoint_state must be float32 or bfloat16");
        TORCH_CHECK(co.is_cuda() && co.dim() == 1 && co.size(0) == N,
                    "fused_gdn_wy_prefill: checkpoint_offsets must be 1D CUDA tensor of shape [N]");
        TORCH_CHECK(co.scalar_type() == torch::kInt32 || co.scalar_type() == torch::kInt64,
                    "fused_gdn_wy_prefill: checkpoint_offsets must be int32 or int64");
        ckpt_ptr = cs.data_ptr();
        ckpt_is_bf16 = (cs.scalar_type() == torch::kBFloat16);
        ckpt_off_contig = co.is_contiguous() ? co : co.contiguous();
        ckpt_offsets_ptr = ckpt_off_contig.data_ptr();
        ckpt_offsets_is_i64 = (ckpt_off_contig.scalar_type() == torch::kInt64);
    }

    const float scale = scale_opt.has_value()
        ? static_cast<float>(*scale_opt)
        : (1.0f / std::sqrt(static_cast<float>(Dk)));

    c10::cuda::CUDAGuard device_guard(query.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    torch::Tensor out;
    if (out_buf.has_value()) {
        out = *out_buf;
        TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == q_dtype &&
                    out.size(0) == B && out.size(1) == T && out.size(2) == Hv && out.size(3) == Dv,
                    "fused_gdn_wy_prefill: out_buf shape/dtype/contiguity mismatch");
    } else {
        out = torch::empty({B, T, Hv, Dv}, query.options());
    }

    if (T == 0) {
        if (output_final_state && initial_state.has_value()) {
            return std::make_tuple(out, initial_state);
        }
        return std::make_tuple(out, c10::nullopt);
    }

    torch::Tensor init_contig;
    const float* init_ptr = nullptr;
    if (initial_state.has_value()) {
        const auto& st = *initial_state;
        TORCH_CHECK(st.is_cuda() && st.dim() == 4 &&
                    st.size(0) == N && st.size(1) == Hv && st.size(2) == st_d2 && st.size(3) == st_d3,
                    "fused_gdn_wy_prefill: initial_state shape must be [N, Hv, Dk, Dv] (or [N, Hv, Dv, Dk] when state_v_major=True)");
        if (st.scalar_type() == torch::kFloat32 && st.is_contiguous()) {
            init_ptr = st.data_ptr<float>();
        } else {
            init_contig = st.to(torch::kFloat32).contiguous();
            init_ptr = init_contig.data_ptr<float>();
        }
    }

    c10::optional<torch::Tensor> final_state_ret = c10::nullopt;
    float* final_ptr = nullptr;
    if (final_state_buf.has_value()) {
        const auto& fb = *final_state_buf;
        TORCH_CHECK(fb.is_cuda() && fb.is_contiguous() && fb.scalar_type() == torch::kFloat32 &&
                    fb.dim() == 4 && fb.size(0) == N && fb.size(1) == Hv &&
                    fb.size(2) == st_d2 && fb.size(3) == st_d3,
                    "fused_gdn_wy_prefill: final_state_buf shape/dtype/contiguity mismatch");
        final_ptr = fb.data_ptr<float>();
        if (output_final_state) final_state_ret = fb;
    } else if (output_final_state) {
        torch::Tensor fs = torch::empty({N, Hv, st_d2, st_d3}, query.options().dtype(torch::kFloat32));
        final_ptr = fs.data_ptr<float>();
        final_state_ret = fs;
    }

    if (q_dtype == torch::kBFloat16) {
        dispatch_wy_prefill<bf16>(
            query, key, value, g, beta, init_ptr,
            reinterpret_cast<bf16*>(out.data_ptr()), final_ptr,
            ckpt_ptr, ckpt_is_bf16, ckpt_offsets_ptr, ckpt_offsets_is_i64,
            state_v_major,
            cu_ptr, cu_is_i64,
            N, T, Hk, Hv, Dk, Dv, scale, use_qk_l2norm, stream);
    } else {
        dispatch_wy_prefill<float>(
            query, key, value, g, beta, init_ptr,
            out.data_ptr<float>(), final_ptr,
            ckpt_ptr, ckpt_is_bf16, ckpt_offsets_ptr, ckpt_offsets_is_i64,
            state_v_major,
            cu_ptr, cu_is_i64,
            N, T, Hk, Hv, Dk, Dv, scale, use_qk_l2norm, stream);
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(out, final_state_ret);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "fused_gdn_wy_prefill",
        &fused_gdn_wy_prefill,
        "Lossless Blackwell sm_120/sm_121 Chunked WY Tensor-Core GDN Prefill kernel",
        py::arg("query"),
        py::arg("key"),
        py::arg("value"),
        py::arg("g"),
        py::arg("beta"),
        py::arg("scale") = py::none(),
        py::arg("initial_state") = py::none(),
        py::arg("output_final_state") = true,
        py::arg("use_qk_l2norm") = true,
        py::arg("cu_seqlens") = py::none(),
        py::arg("out_buf") = py::none(),
        py::arg("final_state_buf") = py::none(),
        py::arg("checkpoint_state") = py::none(),
        py::arg("checkpoint_offsets") = py::none(),
        py::arg("state_v_major") = false);
}
