"""Blackwell 256-bit M=1..8 batch-invariant BF16 linear kernel wrapper."""

from __future__ import annotations

import torch

from sylph.ext_loader import load_ext


def bf16_linear_bi(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute `x @ weight.T` using 256-bit M=1..8 weight-reuse BF16 CUDA kernel."""
    xc = x if x.is_contiguous() else x.contiguous()
    return load_ext("linear_bi").bf16_linear_bi(xc, weight)
