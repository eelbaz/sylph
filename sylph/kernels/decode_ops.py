"""Fused Qwen4 decode ops: HyperConnection (GatedResidual), Shared Expert, and Router TopK."""

from __future__ import annotations

import torch

from sylph.ext_loader import load_ext


def fused_router_topk_bf16(
    x: torch.Tensor, w_gate: torch.Tensor, topk: int = 8, renormalize: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused BF16 router GEMV + FP32 softmax + deterministic top-k + optional renormalize."""
    xc = x if x.is_contiguous() else x.contiguous()
    wc = w_gate if w_gate.is_contiguous() else w_gate.contiguous()
    return load_ext("qwen4_decode_ops").fused_router_topk_bf16_two_stage(
        xc, wc, int(topk), bool(renormalize)
    )


def fused_shared_expert_bf16(
    x: torch.Tensor,
    w_gu: torch.Tensor,
    w_dn: torch.Tensor,
    w_gate: torch.Tensor,
    out_add: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused Qwen4 shared_expert + sigmoid(shared_expert_gate) + optional residual add."""
    xc = x if x.is_contiguous() else x.contiguous()
    oa = None if out_add is None else (out_add if out_add.is_contiguous() else out_add.contiguous())
    return load_ext("qwen4_decode_ops").fused_shared_expert_bf16(xc, w_gu, w_dn, w_gate, oa)


def fused_hc_post_mix(
    hidden_states: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor | None = None,
    hc_count: int = 4,
    shared: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused Qwen4Exp GatedResidual combine (post-mix)."""
    xc = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    bc = block_output if block_output.is_contiguous() else block_output.contiguous()
    ic = None if injection is None else (injection if injection.is_contiguous() else injection.contiguous())
    sc = None if shared is None else (shared if shared.is_contiguous() else shared.contiguous())
    sgc = None if shared_gate is None else (shared_gate if shared_gate.is_contiguous() else shared_gate.contiguous())
    return load_ext("qwen4_decode_ops").fused_hc_post_mix(xc, bc, ic, int(hc_count), sc, sgc)


def fused_hc_combine_and_mix(
    hidden_states: torch.Tensor,
    prev_block_output: torch.Tensor | None,
    prev_injection: torch.Tensor | None,
    norm_weight: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_inject: torch.Tensor | None = None,
    *,
    hc_lowrank: int = 256,
    hc_count: int = 4,
    eps: float = 1e-6,
    shared: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Qwen4Exp GatedResidual combine + GroupedGemmaRMSNorm + lowrank SiLU + gate mix."""
    xc = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    bc = None if prev_block_output is None else (prev_block_output if prev_block_output.is_contiguous() else prev_block_output.contiguous())
    ic = None if prev_injection is None else (prev_injection if prev_injection.is_contiguous() else prev_injection.contiguous())
    sc = None if shared is None else (shared if shared.is_contiguous() else shared.contiguous())
    sgc = None if shared_gate is None else (shared_gate if shared_gate.is_contiguous() else shared_gate.contiguous())
    return load_ext("qwen4_decode_ops").fused_hc_combine_and_mix(
        xc, bc, ic, norm_weight, w_down, w_up, w_inject, int(hc_lowrank), int(hc_count), float(eps), sc, sgc
    )
