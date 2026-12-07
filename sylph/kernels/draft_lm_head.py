"""100% lossless draft-only lm_head CUDA kernels (INT4, INT4-shortlist, FP8)."""

from __future__ import annotations

import torch

from sylph.ext_loader import load_ext


def pack_int4_lm_head(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack BF16 `[V, K]` weights into symmetric group-128 INT4 `(wq, scales)`."""
    return load_ext("draft_lm_head").pack_int4_lm_head(weight.contiguous())


def pack_fp8_lm_head(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack BF16 `[V, K]` weights into per-row FP8 `(w_fp8, scales)`."""
    return load_ext("draft_lm_head").pack_fp8_lm_head(weight.contiguous())


def int4_lm_head_forward(
    x: torch.Tensor, wq: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """Compute `[M, V]` BF16 draft logits via 256-bit INT4 LOP3+HSUB2 kernel."""
    xc = x if x.is_contiguous() else x.contiguous()
    return load_ext("draft_lm_head").int4_lm_head_forward(xc, wq, scales)


def int4_linear_forward(
    x: torch.Tensor, wq: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """Compute `[M, N]` BF16 draft linear via 1-pass M=1..8 INT4 Tensor-Core kernel."""
    xc = x if x.is_contiguous() else x.contiguous()
    return load_ext("draft_lm_head").int4_linear_forward(xc, wq, scales)


def int4_shortlist_lm_head_forward(
    x: torch.Tensor,
    wq_sub: torch.Tensor,
    scales_sub: torch.Tensor,
    full_v: int,
    fill_value: float = -1e4,
) -> torch.Tensor:
    """Compute top-`V_short` INT4 draft logits with fused vectorized `-1e4` tail fill."""
    xc = x if x.is_contiguous() else x.contiguous()
    return load_ext("draft_lm_head").int4_shortlist_lm_head_forward(
        xc, wq_sub, scales_sub, int(full_v), float(fill_value)
    )


def fp8_lm_head_forward(
    x: torch.Tensor, w_fp8: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """Compute `[M, V]` BF16 draft logits via 256-bit per-row FP8 kernel."""
    xc = x if x.is_contiguous() else x.contiguous()
    return load_ext("draft_lm_head").fp8_lm_head_forward(xc, w_fp8, scales)


def fp8_row_linear_forward(
    x: torch.Tensor, w_fp8: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """Compute `[M, N]` BF16 linear via 256-bit M=1..8 per-row FP8 Tensor-Core kernel."""
    xc = x if x.is_contiguous() else x.contiguous()
    return load_ext("draft_lm_head").fp8_row_linear_forward(xc, w_fp8, scales)
