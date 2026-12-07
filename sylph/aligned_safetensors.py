"""Write 16-byte / 32-byte aligned safetensors files (BF16, FP8 E4M3, FP32, etc.)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import torch

_TORCH_TO_SF_DTYPE: dict[torch.dtype, str] = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float8_e4m3fn: "F8_E4M3",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}


def save_file_aligned(
    tensors: dict[str, torch.Tensor],
    filename: str | Path,
    alignment: int = 32,
    metadata: dict[str, str] | None = None,
) -> int:
    """Save tensors to safetensors with every tensor aligned to `alignment` bytes."""
    header: dict[str, object] = {}
    data_parts: list[bytes] = []
    offset = 0

    if metadata:
        header["__metadata__"] = metadata

    for key in sorted(tensors.keys()):
        t = tensors[key].contiguous().cpu()
        sf_dtype = _TORCH_TO_SF_DTYPE.get(t.dtype)
        if sf_dtype is None:
            raise ValueError(f"Unsupported dtype {t.dtype} for tensor {key!r}")

        if t.dtype == torch.bfloat16:
            raw = t.view(torch.uint16).numpy().tobytes()
        elif t.dtype == torch.float8_e4m3fn:
            raw = t.view(torch.uint8).numpy().tobytes()
        else:
            raw = t.numpy().tobytes()
        byte_size = len(raw)

        pad_before = (alignment - (offset % alignment)) % alignment
        if pad_before > 0:
            data_parts.append(b"\x00" * pad_before)
            offset += pad_before

        header[key] = {
            "dtype": sf_dtype,
            "shape": list(t.shape),
            "data_offsets": [offset, offset + byte_size],
        }
        data_parts.append(raw)
        offset += byte_size

    header_json = json.dumps(header, separators=(",", ":")).encode("utf-8")
    remainder = (8 + len(header_json)) % alignment
    if remainder != 0:
        header_json += b" " * (alignment - remainder)

    data_start = 8 + len(header_json)
    with open(filename, "wb") as f:
        f.write(struct.pack("<Q", len(header_json)))
        f.write(header_json)
        for part in data_parts:
            f.write(part)

    return data_start
