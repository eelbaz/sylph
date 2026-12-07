"""Blackwell 256-bit cross-token dedup MoE (BF16 & Block-FP8) and native FP8 TC prefill wrappers."""

from __future__ import annotations

import torch

from sylph.ext_loader import load_ext


def fused_moe_bf16_batch(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    eids: torch.Tensor,
    rw: torch.Tensor,
    out: torch.Tensor | None = None,
    gate_second: bool = False,
) -> torch.Tensor:
    """256-bit M=1..8 cross-token dedup BF16 MoE megakernel."""
    xc = x if x.is_contiguous() else x.contiguous()
    return load_ext("moe_bf16").fused_moe_bf16_batch(
        xc, w1, w2, eids.to(torch.int32).contiguous(), rw.to(torch.float32).contiguous(), out, gate_second
    )


def fused_moe_fp8_block128(
    x: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    eids: torch.Tensor,
    rw: torch.Tensor,
    out: torch.Tensor | None = None,
    gate_second: bool = False,
) -> torch.Tensor:
    """256-bit M=1..8/16 cross-token dedup 128x128 Block-FP8 MoE megakernel."""
    xc = x if x.is_contiguous() else x.contiguous()
    return load_ext("moe_fp8").fused_moe_fp8_block128(
        xc,
        w1,
        w1_scale,
        w2,
        w2_scale,
        eids.to(torch.int32).contiguous(),
        rw.to(torch.float32).contiguous(),
        out,
        gate_second,
    )


def dequant_fp8_block128_active(
    w_fp8: torch.Tensor, scales: torch.Tensor, active_eids: torch.Tensor
) -> torch.Tensor:
    """Fused 1-pass active-expert 128x128 Block-FP8 -> BF16 dequantization."""
    return load_ext("moe_fp8").dequant_fp8_block128_active(
        w_fp8, scales, active_eids.to(torch.int32).contiguous()
    )


def fused_moe_fp8_prefill(
    x: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    eids: torch.Tensor,
    rw: torch.Tensor,
    out: torch.Tensor | None = None,
    gate_second: bool = False,
) -> torch.Tensor:
    """Native Blackwell sm_120/sm_121 mma.sync.m16n8k32 FP8 Tensor-Core grouped-GEMM prefill."""
    xc = x if x.is_contiguous() else x.contiguous()
    return load_ext("moe_fp8_prefill").fused_moe_fp8_prefill(
        xc,
        w1,
        w1_scale,
        w2,
        w2_scale,
        eids.to(torch.int32).contiguous(),
        rw.to(torch.float32).contiguous(),
        out,
        gate_second,
    )


def fused_moe_nvfp4(
    x: torch.Tensor,
    w1: torch.Tensor,
    w1_s: torch.Tensor,
    w1_s2: torch.Tensor,
    w2: torch.Tensor,
    w2_s: torch.Tensor,
    w2_s2: torch.Tensor,
    eids: torch.Tensor,
    rw: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    gate_second: bool = True,
    scales_swizzled: bool = True,
    rows_per_warp_override: int = 0,
) -> torch.Tensor:
    """256-bit M=1..16 dedup NVFP4 (E2M1 group-16) MoE for sm_120 & sm_121."""
    xc = x if x.is_contiguous() else x.contiguous()
    res = torch.empty_like(xc) if out is None else out
    load_ext("moe_nvfp4").fused_moe_nvfp4(
        xc,
        w1,
        w1_s,
        w1_s2,
        w2,
        w2_s,
        w2_s2,
        eids.to(torch.int32).contiguous(),
        rw.to(torch.float32).contiguous(),
        res,
        bool(gate_second),
        bool(scales_swizzled),
        int(rows_per_warp_override),
    )
    return res
