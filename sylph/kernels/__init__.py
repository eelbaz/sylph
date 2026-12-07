"""Typed Python wrappers for Sylph's formally verified Blackwell CUDA & C++ kernels."""

from sylph.kernels.decode_ops import (
    fused_hc_combine_and_mix,
    fused_hc_post_mix,
    fused_router_topk_bf16,
    fused_shared_expert_bf16,
)
from sylph.kernels.draft_lm_head import (
    fp8_lm_head_forward,
    fp8_row_linear_forward,
    int4_linear_forward,
    int4_lm_head_forward,
    int4_shortlist_lm_head_forward,
    pack_fp8_lm_head,
    pack_int4_lm_head,
)
from sylph.kernels.gdn import fused_gdn_wy_prefill
from sylph.kernels.linear import bf16_linear_bi
from sylph.kernels.moe import (
    dequant_fp8_block128_active,
    fused_moe_bf16_batch,
    fused_moe_fp8_block128,
    fused_moe_fp8_prefill,
    fused_moe_nvfp4,
)
from sylph.kernels.ple_pread import AsyncPlePrefetcher, pread_rows_multi_fd

__all__ = [
    "AsyncPlePrefetcher",
    "bf16_linear_bi",
    "dequant_fp8_block128_active",
    "fp8_lm_head_forward",
    "fp8_row_linear_forward",
    "fused_gdn_wy_prefill",
    "fused_hc_combine_and_mix",
    "fused_hc_post_mix",
    "fused_moe_bf16_batch",
    "fused_moe_fp8_block128",
    "fused_moe_fp8_prefill",
    "fused_moe_nvfp4",
    "fused_router_topk_bf16",
    "fused_shared_expert_bf16",
    "int4_linear_forward",
    "int4_lm_head_forward",
    "int4_shortlist_lm_head_forward",
    "pack_fp8_lm_head",
    "pack_int4_lm_head",
    "pread_rows_multi_fd",
]
