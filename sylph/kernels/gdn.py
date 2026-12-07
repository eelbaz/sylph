"""Lossless Blackwell sm_120/sm_121 Chunked WY Tensor-Core GDN prefill wrapper."""

from __future__ import annotations

import torch

from sylph.ext_loader import load_ext


def fused_gdn_wy_prefill(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    use_qk_l2norm: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    out_buf: torch.Tensor | None = None,
    final_state_buf: torch.Tensor | None = None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    state_v_major: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Single-kernel register-resident Chunked WY Tensor-Core GDN prefill (3.55x vs vLLM FLA)."""
    return load_ext("gdn_wy_prefill").fused_gdn_wy_prefill(
        query,
        key,
        value,
        g,
        beta,
        scale,
        initial_state,
        bool(output_final_state),
        bool(use_qk_l2norm),
        cu_seqlens,
        out_buf,
        final_state_buf,
        checkpoint_state,
        checkpoint_offsets,
        bool(state_v_major),
    )
