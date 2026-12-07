// Native Blackwell sm_121 FP8 Tensor-Core (mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32)
// 128x128 Block-FP8 Grouped-GEMM Prefill MoE Kernels for Qwen4-35B-A3B-FP8.
//
// Exposes:
//   1. quant_bf16_to_fp8_1x128(x [T, K] bf16) -> (x_fp8 [T, K] e4m3fn, x_scale [T, K/128] fp32)
//   2. fp8_block128_grouped_gemm(a_fp8, a_scale, b_fp8, b_scale, offs, out_bf16=None) -> out [T, N] bf16
//   3. fused_swiglu_quant_fp8_1x128(gu [T, 2*I] bf16, gate_second=False) -> (h_fp8 [T, I] e4m3fn, h_scale [T, I/128] fp32)
//   4. fused_moe_fp8_prefill(x, w1, w1_s, w2, w2_s, eids, rw, out_bf16=None, gate_second=False) -> out [M, H] bf16
//
// Architecture highlights:
//   - Direct FP8 weight reads (ZERO FP8->BF16 weight materialization -> 5x less DRAM traffic!)
//   - Works identically on cudaMalloc AND 32B-aligned zero-copy safetensors mmap views (GB10 unified memory)
//   - BK = 128 exact match to 128x128 block-scale boundary: 4 x mma.sync.aligned.m16n8k32 per K-block,
//     single FP32 block scale multiply per 128-K block into persistent FP32 accumulators
//   - 2-stage cp.async.cg.shared.global software pipeline + XOR-swizzled SMEM + ldmatrix.m8n8.x4
//     (zero SMEM bank conflicts, zero padding waste)
//   - ZERO static torch::Tensor scratch (100% CUDA-graph & multi-pool safe)
//   - Deterministic zero-atomic weighted scatter-reduce via inverse token-slot map

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cstdint>
#include <tuple>

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

// ============================================================================
// PTX Helpers (sm_121 / sm_89+ FP8 MMA, ldmatrix, cp.async)
// ============================================================================

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16_l2_256(uint32_t saddr, const void* gptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                 :: "r"(saddr), "l"(gptr));
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(saddr), "l"(gptr));
#endif
}

__device__ __forceinline__ void cp_async_cg_16_pred(uint32_t saddr, const void* gptr, int src_size) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gptr), "r"(src_size));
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

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_f4_to_fp8x4(float f0, float f1, float f2, float f3, float inv_scale) {
    __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(
        make_float2(f0 * inv_scale, f1 * inv_scale), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(
        make_float2(f2 * inv_scale, f3 * inv_scale), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
}

// ============================================================================
// 1. quant_bf16_to_fp8_1x128: 1 warp per 128-element row block
// ============================================================================

__global__ void quant_bf16_to_fp8_1x128_kernel(
    const bf16* __restrict__ x,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scale,
    int T,
    int K) {
    const int k_blks = K >> 7;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_warps = T * k_blks;
    if (warp_id >= total_warps) return;

    const int t = warp_id / k_blks;
    const int kb = warp_id - t * k_blks;
    const size_t elem_off = (size_t)t * K + (size_t)kb * 128 + lane * 4;

    uint2 v = *reinterpret_cast<const uint2*>(x + elem_off);
    const bf162* b2 = reinterpret_cast<const bf162*>(&v);
    float2 f01 = __bfloat1622float2(b2[0]);
    float2 f23 = __bfloat1622float2(b2[1]);

    float amax = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset));
    }
    const float scale = fmaxf(amax * (1.0f / 448.0f), 1e-10f);
    const float inv_scale = 1.0f / scale;

    if (lane == 0) {
        x_scale[(size_t)t * k_blks + kb] = scale;
    }
    uint32_t q4 = pack_f4_to_fp8x4(f01.x, f01.y, f23.x, f23.y, inv_scale);
    *reinterpret_cast<uint32_t*>(x_fp8 + elem_off) = q4;
}

std::tuple<torch::Tensor, torch::Tensor> quant_bf16_to_fp8_1x128(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "quant_bf16_to_fp8_1x128: x must be on CUDA");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "quant_bf16_to_fp8_1x128: x must be bfloat16");
    TORCH_CHECK(x.is_contiguous(), "quant_bf16_to_fp8_1x128: x must be contiguous");
    TORCH_CHECK(x.dim() == 2, "quant_bf16_to_fp8_1x128: x must be 2D [T, K]");
    const int T = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    TORCH_CHECK(K >= 128 && (K % 128) == 0, "quant_bf16_to_fp8_1x128: K must be a positive multiple of 128");

    auto x_fp8 = torch::empty({T, K}, x.options().dtype(torch::kFloat8_e4m3fn));
    auto x_scale = torch::empty({T, K >> 7}, x.options().dtype(torch::kFloat32));
    if (T == 0) return {x_fp8, x_scale};

    constexpr int WARPS_PER_BLOCK = 8;
    constexpr int THREADS = WARPS_PER_BLOCK * 32;
    const int total_warps = T * (K >> 7);
    const int grid = (total_warps + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto stream = at::cuda::getCurrentCUDAStream();

    quant_bf16_to_fp8_1x128_kernel<<<grid, THREADS, 0, stream>>>(
        reinterpret_cast<const bf16*>(x.data_ptr()),
        reinterpret_cast<uint8_t*>(x_fp8.data_ptr()),
        x_scale.data_ptr<float>(),
        T, K);
    return {x_fp8, x_scale};
}

// ============================================================================
// 2. fp8_block128_grouped_gemm: Native Blackwell sm_121 FP8 Tensor-Core GEMM
// ============================================================================

template <int BM, int BN, int WM_WARPS, int WN_WARPS>
__global__ void fp8_block128_grouped_gemm_kernel(
    const uint8_t* __restrict__ a_fp8,
    const float* __restrict__ a_scale,
    const uint8_t* __restrict__ b_fp8,
    const float* __restrict__ b_scale,
    const int* __restrict__ offs,
    bf16* __restrict__ out_bf16,
    int N,
    int K) {
    constexpr int BK = 128;
    constexpr int STAGES = 2;
    constexpr int THREADS = WM_WARPS * WN_WARPS * 32;
    constexpr int WM = BM / WM_WARPS;
    constexpr int WN = BN / WN_WARPS;
    constexpr int WARP_M_TILES = WM / 16;
    constexpr int WARP_N_TILES = WN / 8;
    static_assert(BM % (WM_WARPS * 16) == 0, "BM must be divisible by WM_WARPS*16");
    static_assert(BN % (WN_WARPS * 16) == 0, "BN must be divisible by WN_WARPS*16");
    static_assert(128 % BN == 0, "BN must divide 128 so each CTA stays in one N-scale block");

    const int n_tile = blockIdx.x;
    const int e = blockIdx.y;
    const int m_split = blockIdx.z;
    const int m_splits = gridDim.z;

    const int start = (e == 0) ? 0 : offs[e - 1];
    const int end = offs[e];
    const int cnt = end - start;
    if (cnt <= m_split * BM) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int warp_m = warp_id / WN_WARPS;
    const int warp_n = warp_id % WN_WARPS;
    const int warp_m_base = warp_m * WM;
    const int warp_n_base = warp_n * WN;

    const int n_base = n_tile * BN;
    const int n_blks = N >> 7;
    const int num_k_blks = K >> 7;
    const int n_blk = n_base >> 7;

    const uint8_t* b_e_base = b_fp8 + ((size_t)e * N + n_base) * K;
    const float* bs_row = b_scale + ((size_t)e * n_blks + n_blk) * num_k_blks;

    __shared__ __align__(128) uint8_t sA[STAGES][BM * BK];
    __shared__ __align__(128) uint8_t sB[STAGES][BN * BK];

    const int m_stride = m_splits * BM;

    for (int m_off = m_split * BM; m_off < cnt; m_off += m_stride) {
        float c_acc[WARP_M_TILES][WARP_N_TILES][4];
        #pragma unroll
        for (int mi = 0; mi < WARP_M_TILES; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < WARP_N_TILES; ++ni) {
                c_acc[mi][ni][0] = 0.f;
                c_acc[mi][ni][1] = 0.f;
                c_acc[mi][ni][2] = 0.f;
                c_acc[mi][ni][3] = 0.f;
            }
        }

        // Helper lambda to issue async loads for (stage, k_blk)
        auto issue_stage = [&](int stage, int k_blk) {
            const size_t k_off = (size_t)k_blk * BK;
            constexpr int A_CHUNKS = BM * 8;  // 16B chunks in [BM, 128]
            #pragma unroll
            for (int idx = tid; idx < A_CHUNKS; idx += THREADS) {
                const int r = idx >> 3;
                const int c16 = idx & 7;
                const int swiz_c16 = c16 ^ (r & 7);
                const uint32_t saddr = smem_u32(&sA[stage][r * BK + (swiz_c16 << 4)]);
                const int g_row = m_off + r;
                const bool valid = (g_row < cnt);
                const uint8_t* gptr = valid
                    ? (a_fp8 + (size_t)(start + g_row) * K + k_off + (c16 << 4))
                    : a_fp8;
                cp_async_cg_16_pred(saddr, gptr, valid ? 16 : 0);
            }

            constexpr int B_CHUNKS = BN * 8;  // 16B chunks in [BN, 128]
            #pragma unroll
            for (int idx = tid; idx < B_CHUNKS; idx += THREADS) {
                const int r = idx >> 3;
                const int c16 = idx & 7;
                const int swiz_c16 = c16 ^ (r & 7);
                const uint32_t saddr = smem_u32(&sB[stage][r * BK + (swiz_c16 << 4)]);
                const uint8_t* gptr = b_e_base + (size_t)r * K + k_off + (c16 << 4);
                cp_async_cg_16_l2_256(saddr, gptr);
            }
            cp_async_commit();
        };

        // Prologue: stage 0 (k_blk = 0)
        issue_stage(0, 0);

        for (int k_blk = 0; k_blk < num_k_blks; ++k_blk) {
            const int cur = k_blk & 1;
            const int nxt = cur ^ 1;

            if (k_blk + 1 < num_k_blks) {
                issue_stage(nxt, k_blk + 1);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();

            const float sb = bs_row[k_blk];
            float s0[WARP_M_TILES], s1[WARP_M_TILES];
            const int g_lane = lane >> 2;
            #pragma unroll
            for (int mi = 0; mi < WARP_M_TILES; ++mi) {
                const int r0 = m_off + warp_m_base + mi * 16 + g_lane;
                const int r1 = r0 + 8;
                s0[mi] = (r0 < cnt) ? (a_scale[(size_t)(start + r0) * num_k_blks + k_blk] * sb) : 0.f;
                s1[mi] = (r1 < cnt) ? (a_scale[(size_t)(start + r1) * num_k_blks + k_blk] * sb) : 0.f;
            }

            float c_blk[WARP_M_TILES][WARP_N_TILES][4];
            #pragma unroll
            for (int mi = 0; mi < WARP_M_TILES; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < WARP_N_TILES; ++ni) {
                    c_blk[mi][ni][0] = 0.f;
                    c_blk[mi][ni][1] = 0.f;
                    c_blk[mi][ni][2] = 0.f;
                    c_blk[mi][ni][3] = 0.f;
                }
            }

            const int mat = lane >> 3;
            const int r_in = lane & 7;

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a_frag[WARP_M_TILES][4];
                #pragma unroll
                for (int mi = 0; mi < WARP_M_TILES; ++mi) {
                    const int row = warp_m_base + mi * 16 + ((mat & 1) << 3) + r_in;
                    const int c16 = (ks << 1) + (mat >> 1);
                    const int swiz_c16 = c16 ^ (row & 7);
                    const uint32_t addr = smem_u32(&sA[cur][row * BK + (swiz_c16 << 4)]);
                    ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], addr);
                }

                uint32_t b_frag[WARP_N_TILES][2];
                #pragma unroll
                for (int ni = 0; ni < WARP_N_TILES; ni += 2) {
                    const int row = warp_n_base + ni * 8 + ((mat >> 1) << 3) + r_in;
                    const int c16 = (ks << 1) + (mat & 1);
                    const int swiz_c16 = c16 ^ (row & 7);
                    const uint32_t addr = smem_u32(&sB[cur][row * BK + (swiz_c16 << 4)]);
                    ldmatrix_x4(b_frag[ni][0], b_frag[ni][1], b_frag[ni + 1][0], b_frag[ni + 1][1], addr);
                }

                #pragma unroll
                for (int mi = 0; mi < WARP_M_TILES; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < WARP_N_TILES; ++ni) {
                        mma_m16n8k32_e4m3(
                            c_blk[mi][ni][0], c_blk[mi][ni][1], c_blk[mi][ni][2], c_blk[mi][ni][3],
                            a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            b_frag[ni][0], b_frag[ni][1]);
                    }
                }
            }

            #pragma unroll
            for (int mi = 0; mi < WARP_M_TILES; ++mi) {
                const float sm0 = s0[mi];
                const float sm1 = s1[mi];
                #pragma unroll
                for (int ni = 0; ni < WARP_N_TILES; ++ni) {
                    c_acc[mi][ni][0] = fmaf(c_blk[mi][ni][0], sm0, c_acc[mi][ni][0]);
                    c_acc[mi][ni][1] = fmaf(c_blk[mi][ni][1], sm0, c_acc[mi][ni][1]);
                    c_acc[mi][ni][2] = fmaf(c_blk[mi][ni][2], sm1, c_acc[mi][ni][2]);
                    c_acc[mi][ni][3] = fmaf(c_blk[mi][ni][3], sm1, c_acc[mi][ni][3]);
                }
            }

            if (k_blk + 2 < num_k_blks) {
                __syncthreads();
            }
        }

        // Epilogue: write BF16 pairs directly to out_bf16
        const int g_lane = lane >> 2;
        const int t_lane = (lane & 3) << 1;
        #pragma unroll
        for (int mi = 0; mi < WARP_M_TILES; ++mi) {
            const int r0 = m_off + warp_m_base + mi * 16 + g_lane;
            const int r1 = r0 + 8;
            const bool v0 = (r0 < cnt);
            const bool v1 = (r1 < cnt);
            const size_t row0_off = (size_t)(start + r0) * N;
            const size_t row1_off = (size_t)(start + r1) * N;
            #pragma unroll
            for (int ni = 0; ni < WARP_N_TILES; ++ni) {
                const int col = n_base + warp_n_base + ni * 8 + t_lane;
                if (v0) {
                    bf162 b01 = __floats2bfloat162_rn(c_acc[mi][ni][0], c_acc[mi][ni][1]);
                    *reinterpret_cast<bf162*>(out_bf16 + row0_off + col) = b01;
                }
                if (v1) {
                    bf162 b23 = __floats2bfloat162_rn(c_acc[mi][ni][2], c_acc[mi][ni][3]);
                    *reinterpret_cast<bf162*>(out_bf16 + row1_off + col) = b23;
                }
            }
        }

        if (m_off + m_stride < cnt) {
            __syncthreads();
        }
    }
}

static void launch_fp8_block128_grouped_gemm(
    const uint8_t* a_ptr,
    const float* as_ptr,
    const uint8_t* b_ptr,
    const float* bs_ptr,
    const int* offs_ptr,
    bf16* out_ptr,
    int T,
    int NE,
    int N,
    int K,
    cudaStream_t stream) {
    if (T == 0 || NE == 0) return;

    const int avg_m = (T + NE - 1) / NE;
    if (avg_m <= 20) {
        constexpr int BM = 32, BN = 128, WMW = 2, WNW = 4;
        const int m_splits = (T > NE * BM * 4) ? std::min(16, (T + NE * BM - 1) / (NE * BM)) : 1;
        dim3 grid(N / BN, NE, m_splits);
        fp8_block128_grouped_gemm_kernel<BM, BN, WMW, WNW><<<grid, WMW * WNW * 32, 0, stream>>>(
            a_ptr, as_ptr, b_ptr, bs_ptr, offs_ptr, out_ptr, N, K);
    } else if (avg_m <= 42) {
        constexpr int BM = 64, BN = 128, WMW = 2, WNW = 4;
        const int m_splits = (T > NE * BM * 4) ? std::min(16, (T + NE * BM - 1) / (NE * BM)) : 1;
        dim3 grid(N / BN, NE, m_splits);
        fp8_block128_grouped_gemm_kernel<BM, BN, WMW, WNW><<<grid, WMW * WNW * 32, 0, stream>>>(
            a_ptr, as_ptr, b_ptr, bs_ptr, offs_ptr, out_ptr, N, K);
    } else {
        constexpr int BM = 128, BN = 64, WMW = 4, WNW = 2;
        const int m_splits = (T > NE * BM * 4) ? std::min(16, (T + NE * BM - 1) / (NE * BM)) : 1;
        dim3 grid(N / BN, NE, m_splits);
        fp8_block128_grouped_gemm_kernel<BM, BN, WMW, WNW><<<grid, WMW * WNW * 32, 0, stream>>>(
            a_ptr, as_ptr, b_ptr, bs_ptr, offs_ptr, out_ptr, N, K);
    }
}

torch::Tensor fp8_block128_grouped_gemm(
    torch::Tensor a_fp8,
    torch::Tensor a_scale,
    torch::Tensor b_fp8,
    torch::Tensor b_scale,
    torch::Tensor offs,
    c10::optional<torch::Tensor> out_bf16 = c10::nullopt) {
    TORCH_CHECK(a_fp8.is_cuda() && a_scale.is_cuda() && b_fp8.is_cuda() &&
                b_scale.is_cuda() && offs.is_cuda(),
                "fp8_block128_grouped_gemm: all tensors must be on CUDA");
    TORCH_CHECK(a_fp8.scalar_type() == torch::kFloat8_e4m3fn && b_fp8.scalar_type() == torch::kFloat8_e4m3fn,
                "fp8_block128_grouped_gemm: a_fp8 and b_fp8 must be float8_e4m3fn");
    TORCH_CHECK(a_scale.scalar_type() == torch::kFloat32 && b_scale.scalar_type() == torch::kFloat32,
                "fp8_block128_grouped_gemm: a_scale and b_scale must be float32");
    TORCH_CHECK(offs.scalar_type() == torch::kInt32,
                "fp8_block128_grouped_gemm: offs must be int32");
    TORCH_CHECK(a_fp8.is_contiguous() && a_scale.is_contiguous() && b_fp8.is_contiguous() &&
                b_scale.is_contiguous() && offs.is_contiguous(),
                "fp8_block128_grouped_gemm: all inputs must be contiguous");

    TORCH_CHECK(a_fp8.dim() == 2 && b_fp8.dim() == 3 && offs.dim() == 1,
                "fp8_block128_grouped_gemm: expected a_fp8 [T, K], b_fp8 [NE, N, K], offs [NE]");
    const int T = static_cast<int>(a_fp8.size(0));
    const int K = static_cast<int>(a_fp8.size(1));
    const int NE = static_cast<int>(b_fp8.size(0));
    const int N = static_cast<int>(b_fp8.size(1));
    TORCH_CHECK(b_fp8.size(2) == K, "fp8_block128_grouped_gemm: K mismatch between a_fp8 and b_fp8");
    TORCH_CHECK(offs.size(0) == NE, "fp8_block128_grouped_gemm: offs length must equal NE");
    TORCH_CHECK(N >= 128 && (N % 128) == 0 && K >= 128 && (K % 128) == 0,
                "fp8_block128_grouped_gemm: N and K must be positive multiples of 128");
    TORCH_CHECK(a_scale.dim() == 2 && a_scale.size(0) == T && a_scale.size(1) == (K >> 7),
                "fp8_block128_grouped_gemm: a_scale must be [T, K/128]");
    TORCH_CHECK(b_scale.dim() == 3 && b_scale.size(0) == NE &&
                b_scale.size(1) == (N >> 7) && b_scale.size(2) == (K >> 7),
                "fp8_block128_grouped_gemm: b_scale must be [NE, N/128, K/128]");
    TORCH_CHECK(((reinterpret_cast<uintptr_t>(a_fp8.data_ptr()) & 15u) == 0) &&
                ((reinterpret_cast<uintptr_t>(b_fp8.data_ptr()) & 15u) == 0),
                "fp8_block128_grouped_gemm: a_fp8 and b_fp8 must be 16-byte aligned");

    torch::Tensor dst;
    if (out_bf16.has_value()) {
        dst = *out_bf16;
        TORCH_CHECK(dst.is_cuda() && dst.scalar_type() == torch::kBFloat16 &&
                    dst.is_contiguous() && dst.dim() == 2 &&
                    dst.size(0) == T && dst.size(1) == N,
                    "fp8_block128_grouped_gemm: out_bf16 must be contiguous [T, N] bfloat16 on CUDA");
    } else {
        dst = torch::empty({T, N}, a_fp8.options().dtype(torch::kBFloat16));
    }
    if (T == 0 || NE == 0) return dst;

    auto stream = at::cuda::getCurrentCUDAStream();
    launch_fp8_block128_grouped_gemm(
        reinterpret_cast<const uint8_t*>(a_fp8.data_ptr()),
        a_scale.data_ptr<float>(),
        reinterpret_cast<const uint8_t*>(b_fp8.data_ptr()),
        b_scale.data_ptr<float>(),
        offs.data_ptr<int>(),
        reinterpret_cast<bf16*>(dst.data_ptr()),
        T, NE, N, K, stream);
    return dst;
}

// ============================================================================
// 3. fused_swiglu_quant_fp8_1x128: single-pass silu(gate)*up + 1x128 FP8 quant
// ============================================================================

__global__ void fused_swiglu_quant_fp8_1x128_kernel(
    const bf16* __restrict__ gu,
    uint8_t* __restrict__ h_fp8,
    float* __restrict__ h_scale,
    const int* __restrict__ valid_T_ptr,
    int T_max,
    int I,
    bool gate_second) {
    const int T = valid_T_ptr ? *valid_T_ptr : T_max;
    const int k_blks = I >> 7;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= T * k_blks) return;

    const int t = warp_id / k_blks;
    const int kb = warp_id - t * k_blks;
    const int col = (kb << 7) + (lane << 2);

    const bf16* row_ptr = gu + (size_t)t * (2 * I);
    const bf16* g_ptr = gate_second ? (row_ptr + I + col) : (row_ptr + col);
    const bf16* u_ptr = gate_second ? (row_ptr + col) : (row_ptr + I + col);

    uint2 gv = *reinterpret_cast<const uint2*>(g_ptr);
    uint2 uv = *reinterpret_cast<const uint2*>(u_ptr);
    const bf162* gb = reinterpret_cast<const bf162*>(&gv);
    const bf162* ub = reinterpret_cast<const bf162*>(&uv);

    float2 g01 = __bfloat1622float2(gb[0]);
    float2 g23 = __bfloat1622float2(gb[1]);
    float2 u01 = __bfloat1622float2(ub[0]);
    float2 u23 = __bfloat1622float2(ub[1]);

    auto silu_mul = [](float g, float u) -> float {
        return __fdividef(g, 1.0f + __expf(-g)) * u;
    };
    float h0 = silu_mul(g01.x, u01.x);
    float h1 = silu_mul(g01.y, u01.y);
    float h2 = silu_mul(g23.x, u23.x);
    float h3 = silu_mul(g23.y, u23.y);

    float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset));
    }
    const float scale = fmaxf(amax * (1.0f / 448.0f), 1e-10f);
    const float inv_scale = 1.0f / scale;

    if (lane == 0) {
        h_scale[(size_t)t * k_blks + kb] = scale;
    }
    uint32_t q4 = pack_f4_to_fp8x4(h0, h1, h2, h3, inv_scale);
    *reinterpret_cast<uint32_t*>(h_fp8 + (size_t)t * I + col) = q4;
}

std::tuple<torch::Tensor, torch::Tensor> fused_swiglu_quant_fp8_1x128(
    torch::Tensor gu,
    bool gate_second = false) {
    TORCH_CHECK(gu.is_cuda(), "fused_swiglu_quant_fp8_1x128: gu must be on CUDA");
    TORCH_CHECK(gu.scalar_type() == torch::kBFloat16, "fused_swiglu_quant_fp8_1x128: gu must be bfloat16");
    TORCH_CHECK(gu.is_contiguous() && gu.dim() == 2,
                "fused_swiglu_quant_fp8_1x128: gu must be contiguous 2D [T, 2*I]");
    const int T = static_cast<int>(gu.size(0));
    const int two_I = static_cast<int>(gu.size(1));
    TORCH_CHECK((two_I & 1) == 0, "fused_swiglu_quant_fp8_1x128: gu width must be even");
    const int I = two_I >> 1;
    TORCH_CHECK(I >= 128 && (I % 128) == 0, "fused_swiglu_quant_fp8_1x128: I must be a positive multiple of 128");

    auto h_fp8 = torch::empty({T, I}, gu.options().dtype(torch::kFloat8_e4m3fn));
    auto h_scale = torch::empty({T, I >> 7}, gu.options().dtype(torch::kFloat32));
    if (T == 0) return {h_fp8, h_scale};

    constexpr int WARPS_PER_BLOCK = 8;
    constexpr int THREADS = WARPS_PER_BLOCK * 32;
    const int total_warps = T * (I >> 7);
    const int grid = (total_warps + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto stream = at::cuda::getCurrentCUDAStream();

    fused_swiglu_quant_fp8_1x128_kernel<<<grid, THREADS, 0, stream>>>(
        reinterpret_cast<const bf16*>(gu.data_ptr()),
        reinterpret_cast<uint8_t*>(h_fp8.data_ptr()),
        h_scale.data_ptr<float>(),
        nullptr, T, I, gate_second);
    return {h_fp8, h_scale};
}

// ============================================================================
// 4. fused_moe_fp8_prefill: End-to-end Blackwell FP8 Tensor-Core Prefill MoE
// ============================================================================

__global__ void moe_count_experts_kernel(
    const int* __restrict__ eids,
    int* __restrict__ counts,
    int T_all,
    int NE) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < T_all) {
        const int eid = eids[idx];
        if (eid >= 0 && eid < NE) {
            atomicAdd(counts + eid, 1);
        }
    }
}

__global__ void moe_prefix_sum_kernel(
    const int* __restrict__ counts,
    int* __restrict__ offs,
    int* __restrict__ write_ptrs,
    int NE) {
    // Single-block scan supporting arbitrary NE (NE=256 completes in 1 warp-tree pass)
    __shared__ int s_warp[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    int carry = 0;
    for (int base = 0; base < NE; base += blockDim.x) {
        const int i = base + tid;
        const int val_orig = (i < NE) ? counts[i] : 0;
        int val = val_orig;

        // Intra-warp inclusive scan
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int up = __shfl_up_sync(0xffffffff, val, o);
            if (lane >= o) val += up;
        }
        if (lane == 31) s_warp[warp] = val;
        __syncthreads();

        // Scan warp totals in warp 0
        if (warp == 0) {
            int wt = (lane < num_warps) ? s_warp[lane] : 0;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                int up = __shfl_up_sync(0xffffffff, wt, o);
                if (lane >= o) wt += up;
            }
            if (lane < num_warps) s_warp[lane] = wt;
        }
        __syncthreads();

        const int warp_prefix = (warp > 0) ? s_warp[warp - 1] : 0;
        const int incl = carry + warp_prefix + val;
        if (i < NE) {
            offs[i] = incl;
            write_ptrs[i] = incl - val_orig;
        }
        carry += s_warp[num_warps - 1];
        __syncthreads();
    }
}

__global__ void moe_scatter_map_kernel(
    const int* __restrict__ eids,
    int* __restrict__ write_ptrs,
    int* __restrict__ sorted_tok,
    int* __restrict__ tok_slot_to_pos,
    int M,
    int E,
    int NE) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int T_all = M * E;
    if (idx >= T_all) return;

    const int eid = eids[idx];
    if (eid >= 0 && eid < NE) {
        const int pos = atomicAdd(write_ptrs + eid, 1);
        sorted_tok[pos] = idx / E;
        tok_slot_to_pos[idx] = pos;
    } else {
        tok_slot_to_pos[idx] = -1;
    }
}

__global__ void moe_gather_fp8_and_scale_kernel(
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_scale,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ valid_T_ptr,
    uint8_t* __restrict__ x_sorted_fp8,
    float* __restrict__ x_sorted_scale,
    int H) {
    // 1 CTA (128 threads) per sorted row: 128 * 16B = 2048B in 1 coalesced pass!
    const int pos = blockIdx.x;
    if (pos >= *valid_T_ptr) return;

    const int tok = sorted_tok[pos];
    const int tid = threadIdx.x;
    const int vecs = H >> 4;  // 16B vectors per row
    const uint4* src = reinterpret_cast<const uint4*>(x_fp8 + (size_t)tok * H);
    uint4* dst = reinterpret_cast<uint4*>(x_sorted_fp8 + (size_t)pos * H);
    for (int j = tid; j < vecs; j += blockDim.x) {
        dst[j] = src[j];
    }

    const int k_blks = H >> 7;
    const float* s_src = x_scale + (size_t)tok * k_blks;
    float* s_dst = x_sorted_scale + (size_t)pos * k_blks;
    for (int j = tid; j < k_blks; j += blockDim.x) {
        s_dst[j] = s_src[j];
    }
}

__global__ void moe_weighted_reduce_kernel(
    const bf16* __restrict__ y_sorted,
    const int* __restrict__ tok_slot_to_pos,
    const float* __restrict__ rw,
    bf16* __restrict__ out_bf16,
    int M,
    int E,
    int H) {
    // 1 CTA (256 threads) per token m: each thread handles 8 BF16s (uint4 = 16B coalesced)
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const int vecs = H >> 3;  // 8 BF16s = 16B per vector
    const int* slot_pos = tok_slot_to_pos + (size_t)m * E;
    const float* rw_m = rw + (size_t)m * E;

    for (int v = tid; v < vecs; v += blockDim.x) {
        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
        float acc4 = 0.f, acc5 = 0.f, acc6 = 0.f, acc7 = 0.f;

        for (int e = 0; e < E; ++e) {
            const int pos = slot_pos[e];
            if (pos >= 0) {
                const float w = rw_m[e];
                const uint4 raw = *reinterpret_cast<const uint4*>(y_sorted + (size_t)pos * H + (v << 3));
                const bf162* b2 = reinterpret_cast<const bf162*>(&raw);
                float2 f0 = __bfloat1622float2(b2[0]);
                float2 f1 = __bfloat1622float2(b2[1]);
                float2 f2 = __bfloat1622float2(b2[2]);
                float2 f3 = __bfloat1622float2(b2[3]);
                acc0 = fmaf(w, f0.x, acc0);
                acc1 = fmaf(w, f0.y, acc1);
                acc2 = fmaf(w, f1.x, acc2);
                acc3 = fmaf(w, f1.y, acc3);
                acc4 = fmaf(w, f2.x, acc4);
                acc5 = fmaf(w, f2.y, acc5);
                acc6 = fmaf(w, f3.x, acc6);
                acc7 = fmaf(w, f3.y, acc7);
            }
        }

        bf162 o0 = __floats2bfloat162_rn(acc0, acc1);
        bf162 o1 = __floats2bfloat162_rn(acc2, acc3);
        bf162 o2 = __floats2bfloat162_rn(acc4, acc5);
        bf162 o3 = __floats2bfloat162_rn(acc6, acc7);
        uint4 out_v;
        out_v.x = *reinterpret_cast<uint32_t*>(&o0);
        out_v.y = *reinterpret_cast<uint32_t*>(&o1);
        out_v.z = *reinterpret_cast<uint32_t*>(&o2);
        out_v.w = *reinterpret_cast<uint32_t*>(&o3);
        *reinterpret_cast<uint4*>(out_bf16 + (size_t)m * H + (v << 3)) = out_v;
    }
}

torch::Tensor fused_moe_fp8_prefill(
    torch::Tensor x,
    torch::Tensor w1,
    torch::Tensor w1_s,
    torch::Tensor w2,
    torch::Tensor w2_s,
    torch::Tensor eids,
    torch::Tensor rw,
    c10::optional<torch::Tensor> out_bf16 = c10::nullopt,
    bool gate_second = false) {
    TORCH_CHECK(x.is_cuda() && w1.is_cuda() && w1_s.is_cuda() &&
                w2.is_cuda() && w2_s.is_cuda() && eids.is_cuda() && rw.is_cuda(),
                "fused_moe_fp8_prefill: all tensors must be on CUDA");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "fused_moe_fp8_prefill: x must be bfloat16");
    TORCH_CHECK(w1.scalar_type() == torch::kFloat8_e4m3fn && w2.scalar_type() == torch::kFloat8_e4m3fn,
                "fused_moe_fp8_prefill: w1 and w2 must be float8_e4m3fn");
    TORCH_CHECK(w1_s.scalar_type() == torch::kFloat32 && w2_s.scalar_type() == torch::kFloat32,
                "fused_moe_fp8_prefill: w1_s and w2_s must be float32");
    TORCH_CHECK(eids.scalar_type() == torch::kInt32 && rw.scalar_type() == torch::kFloat32,
                "fused_moe_fp8_prefill: eids must be int32 and rw must be float32");
    TORCH_CHECK(x.is_contiguous() && w1.is_contiguous() && w1_s.is_contiguous() &&
                w2.is_contiguous() && w2_s.is_contiguous() && eids.is_contiguous() && rw.is_contiguous(),
                "fused_moe_fp8_prefill: all inputs must be contiguous");

    TORCH_CHECK(x.dim() == 2 && eids.dim() == 2 && rw.dim() == 2 &&
                w1.dim() == 3 && w2.dim() == 3 && w1_s.dim() == 3 && w2_s.dim() == 3,
                "fused_moe_fp8_prefill: invalid tensor ranks");

    const int M = static_cast<int>(x.size(0));
    const int H = static_cast<int>(x.size(1));
    const int E = static_cast<int>(eids.size(1));
    const int NE = static_cast<int>(w1.size(0));
    const int two_I = static_cast<int>(w1.size(1));
    const int I = static_cast<int>(w2.size(2));

    TORCH_CHECK(eids.size(0) == M && rw.size(0) == M && rw.size(1) == E,
                "fused_moe_fp8_prefill: eids/rw shape mismatch");
    TORCH_CHECK(two_I == 2 * I && w1.size(2) == H && w2.size(0) == NE && w2.size(1) == H,
                "fused_moe_fp8_prefill: w1/w2 shape mismatch");
    TORCH_CHECK(H >= 128 && (H % 128) == 0 && I >= 128 && (I % 128) == 0,
                "fused_moe_fp8_prefill: H and I must be positive multiples of 128");
    TORCH_CHECK(w1_s.size(0) == NE && w1_s.size(1) == (two_I >> 7) && w1_s.size(2) == (H >> 7),
                "fused_moe_fp8_prefill: w1_s shape mismatch");
    TORCH_CHECK(w2_s.size(0) == NE && w2_s.size(1) == (H >> 7) && w2_s.size(2) == (I >> 7),
                "fused_moe_fp8_prefill: w2_s shape mismatch");
    TORCH_CHECK(((reinterpret_cast<uintptr_t>(w1.data_ptr()) & 15u) == 0) &&
                ((reinterpret_cast<uintptr_t>(w2.data_ptr()) & 15u) == 0),
                "fused_moe_fp8_prefill: w1 and w2 must be 16-byte aligned");

    torch::Tensor dst;
    if (out_bf16.has_value()) {
        dst = *out_bf16;
        TORCH_CHECK(dst.is_cuda() && dst.scalar_type() == torch::kBFloat16 &&
                    dst.is_contiguous() && dst.dim() == 2 &&
                    dst.size(0) == M && dst.size(1) == H,
                    "fused_moe_fp8_prefill: out_bf16 must be contiguous [M, H] bfloat16 on CUDA");
    } else {
        dst = torch::empty({M, H}, x.options().dtype(torch::kBFloat16));
    }
    if (M == 0) return dst;
    if (E == 0 || NE == 0) {
        dst.zero_();
        return dst;
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    const int T = M * E;
    auto i32_opts = x.options().dtype(torch::kInt32);

    // 1. Quantize x [M, H] ONCE before expanding by E experts (8x less quant work!)
    auto [x_fp8, x_scale] = quant_bf16_to_fp8_1x128(x);

    // 2. Fast GPU counting sort + inverse token-slot map (zero host sync, skips invalid eids)
    auto counts = torch::zeros({NE}, i32_opts);
    auto offs = torch::empty({NE}, i32_opts);
    auto write_ptrs = torch::empty({NE}, i32_opts);
    auto sorted_tok = torch::empty({T}, i32_opts);
    auto tok_slot_to_pos = torch::empty({T}, i32_opts);

    {
        constexpr int C_THREADS = 256;
        const int c_grid = (T + C_THREADS - 1) / C_THREADS;
        moe_count_experts_kernel<<<c_grid, C_THREADS, 0, stream>>>(
            eids.data_ptr<int>(), counts.data_ptr<int>(), T, NE);

        const int p_threads = (NE <= 256) ? 256 : ((NE <= 512) ? 512 : 1024);
        moe_prefix_sum_kernel<<<1, p_threads, 0, stream>>>(
            counts.data_ptr<int>(), offs.data_ptr<int>(), write_ptrs.data_ptr<int>(), NE);

        moe_scatter_map_kernel<<<c_grid, C_THREADS, 0, stream>>>(
            eids.data_ptr<int>(), write_ptrs.data_ptr<int>(),
            sorted_tok.data_ptr<int>(), tok_slot_to_pos.data_ptr<int>(), M, E, NE);
    }

    const int* valid_T_ptr = offs.data_ptr<int>() + (NE - 1);

    // 3. Gather quantized FP8 activations & scales into expert-grouped order
    auto x_sorted_fp8 = torch::empty({T, H}, x.options().dtype(torch::kFloat8_e4m3fn));
    auto x_sorted_scale = torch::empty({T, H >> 7}, x.options().dtype(torch::kFloat32));
    {
        constexpr int G_THREADS = 128;
        moe_gather_fp8_and_scale_kernel<<<T, G_THREADS, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(x_fp8.data_ptr()),
            x_scale.data_ptr<float>(),
            sorted_tok.data_ptr<int>(),
            valid_T_ptr,
            reinterpret_cast<uint8_t*>(x_sorted_fp8.data_ptr()),
            x_sorted_scale.data_ptr<float>(),
            H);
    }

    // 4. GEMM1: gu [T, 2*I] = x_sorted @ w1^T (native Blackwell FP8 Tensor Cores)
    auto gu = torch::empty({T, two_I}, x.options().dtype(torch::kBFloat16));
    launch_fp8_block128_grouped_gemm(
        reinterpret_cast<const uint8_t*>(x_sorted_fp8.data_ptr()),
        x_sorted_scale.data_ptr<float>(),
        reinterpret_cast<const uint8_t*>(w1.data_ptr()),
        w1_s.data_ptr<float>(),
        offs.data_ptr<int>(),
        reinterpret_cast<bf16*>(gu.data_ptr()),
        T, NE, two_I, H, stream);

    // 5. Fused SwiGLU + 1x128 FP8 quant (single pass, no intermediate BF16 h)
    auto h_fp8 = torch::empty({T, I}, x.options().dtype(torch::kFloat8_e4m3fn));
    auto h_scale = torch::empty({T, I >> 7}, x.options().dtype(torch::kFloat32));
    {
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int THREADS = WARPS_PER_BLOCK * 32;
        const int total_warps = T * (I >> 7);
        const int grid = (total_warps + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        fused_swiglu_quant_fp8_1x128_kernel<<<grid, THREADS, 0, stream>>>(
            reinterpret_cast<const bf16*>(gu.data_ptr()),
            reinterpret_cast<uint8_t*>(h_fp8.data_ptr()),
            h_scale.data_ptr<float>(),
            valid_T_ptr, T, I, gate_second);
    }

    // 6. GEMM2: y_sorted [T, H] = h_fp8 @ w2^T (native Blackwell FP8 Tensor Cores)
    auto y_sorted = torch::empty({T, H}, x.options().dtype(torch::kBFloat16));
    launch_fp8_block128_grouped_gemm(
        reinterpret_cast<const uint8_t*>(h_fp8.data_ptr()),
        h_scale.data_ptr<float>(),
        reinterpret_cast<const uint8_t*>(w2.data_ptr()),
        w2_s.data_ptr<float>(),
        offs.data_ptr<int>(),
        reinterpret_cast<bf16*>(y_sorted.data_ptr()),
        T, NE, H, I, stream);

    // 7. Deterministic zero-atomic weighted scatter-reduce into out [M, H] bf16
    {
        constexpr int R_THREADS = 256;
        moe_weighted_reduce_kernel<<<M, R_THREADS, 0, stream>>>(
            reinterpret_cast<const bf16*>(y_sorted.data_ptr()),
            tok_slot_to_pos.data_ptr<int>(),
            rw.data_ptr<float>(),
            reinterpret_cast<bf16*>(dst.data_ptr()),
            M, E, H);
    }

    return dst;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quant_bf16_to_fp8_1x128", &quant_bf16_to_fp8_1x128,
          "Fused warp-level BF16 -> 1x128 Block-FP8 (e4m3fn + fp32 scale) quantization",
          py::arg("x"));
    m.def("fp8_block128_grouped_gemm", &fp8_block128_grouped_gemm,
          "Native Blackwell sm_121 FP8 Tensor-Core 128x128 Block-FP8 Grouped GEMM",
          py::arg("a_fp8"), py::arg("a_scale"), py::arg("b_fp8"), py::arg("b_scale"),
          py::arg("offs"), py::arg("out_bf16") = py::none());
    m.def("fused_swiglu_quant_fp8_1x128", &fused_swiglu_quant_fp8_1x128,
          "Fused single-pass SwiGLU + 1x128 Block-FP8 quantization",
          py::arg("gu"), py::arg("gate_second") = false);
    m.def("fused_moe_fp8_prefill", &fused_moe_fp8_prefill,
          "End-to-end native Blackwell sm_121 FP8 Tensor-Core prefill MoE",
          py::arg("x"), py::arg("w1"), py::arg("w1_s"), py::arg("w2"), py::arg("w2_s"),
          py::arg("eids"), py::arg("rw"), py::arg("out_bf16") = py::none(),
          py::arg("gate_second") = false);
}
