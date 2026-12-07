"""Single DRY Blackwell (sm_120 / sm_121) CUDA & C++ extension loader for Sylph."""

from __future__ import annotations

import glob
import os
import sys
from typing import Any

import torch

_EXT_CACHE: dict[str, Any] = {}

_EXT_SPECS: dict[str, tuple[str, str, list[str], list[str]]] = {
    "pread_ngram": ("pread_ngram.cpp", "cpp", ["-O3", "-fopenmp"], ["-fopenmp"]),
    "linear_bi": ("fused_linear_bi.cu", "cuda", ["-O3", "--use_fast_math"], []),
    "moe_bf16": ("fused_moe_bf16.cu", "cuda", ["-O3", "--use_fast_math"], []),
    "moe_fp8": ("fused_moe_fp8.cu", "cuda", ["-O3", "--use_fast_math"], []),
    "moe_fp8_prefill": ("fused_moe_fp8_prefill.cu", "cuda", ["-O3", "--use_fast_math"], []),
    "moe_nvfp4": ("fused_moe_nvfp4.cu", "cuda", ["-O3", "--use_fast_math"], []),
    "draft_lm_head": ("fused_draft_lm_head.cu", "cuda", ["-O3", "--use_fast_math"], []),
    "qwen4_decode_ops": ("fused_qwen4_decode_ops.cu", "cuda", ["-O3"], []),
    "gdn_wy_prefill": ("fused_gdn_wy_prefill.cu", "cuda", ["-O3"], []),
}


def csrc_dir() -> str:
    """Return absolute path to Sylph's CUDA/C++ source directory."""
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "csrc"))


def detect_cuda_arch() -> str:
    """Detect local Blackwell compute capability (`12.0` RTX PRO 6000 or `12.1` GB10)."""
    env = os.environ.get("TORCH_CUDA_ARCH_LIST")
    if env:
        return env
    if torch.cuda.is_available():
        maj, mn = torch.cuda.get_device_capability(0)
        return f"{maj}.{mn}"
    return "12.0;12.1"


def cuda_include_flags() -> list[str]:
    """Discover CUDA header include paths across pip nvidia-* wheels and /usr/local/cuda."""
    flags: list[str] = []
    seen: set[str] = set()
    for pat in (
        "/usr/local/lib/python*/dist-packages/nvidia/*/include",
        "/usr/local/lib/python*/site-packages/nvidia/*/include",
        "/usr/local/cuda/include",
    ):
        for p in sorted(glob.glob(pat)):
            if os.path.isdir(p) and p not in seen:
                seen.add(p)
                flags.append(f"-I{p}")
    return flags


def build_dir(name: str) -> str:
    """Return isolated build directory keyed by extension, Python, PyTorch, and SM arch."""
    root = os.environ.get("SYLPH_EXT_CACHE_DIR", "/tmp/sylph_ext_cache")
    py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    tv = torch.__version__.split("+")[0].replace(".", "_")
    arch_tag = detect_cuda_arch().replace(".", "").replace(";", "_")
    d = os.path.join(root, f"{name}_{py_tag}_t{tv}_sm{arch_tag}")
    os.makedirs(d, exist_ok=True)
    return d


def load_ext(name: str) -> Any:
    """Compile (once) and cache a Sylph C++/CUDA extension by registered key."""
    if name in _EXT_CACHE:
        return _EXT_CACHE[name]
    if name not in _EXT_SPECS:
        raise KeyError(f"Unknown Sylph extension: {name!r}")

    src_name, kind, flags, ldflags = _EXT_SPECS[name]
    src_path = os.path.join(csrc_dir(), src_name)
    from torch.utils.cpp_extension import load

    if kind == "cpp":
        ext = load(
            name=f"sylph_{name}",
            sources=[src_path],
            extra_cflags=flags,
            extra_ldflags=ldflags,
            build_directory=build_dir(name),
            verbose=False,
        )
    else:
        arch = detect_cuda_arch()
        # Enable sm_120a / sm_121a arch-specific native Blackwell instructions (cvt.e2m1x2) for moe_nvfp4
        prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        use_a = name == "moe_nvfp4" and arch in ("12.0", "12.1")
        target_arch = f"{arch}a" if use_a else arch
        os.environ["TORCH_CUDA_ARCH_LIST"] = target_arch
        try:
            ext = load(
                name=f"sylph_{name}",
                sources=[src_path],
                extra_cuda_cflags=flags + cuda_include_flags(),
                build_directory=build_dir(f"{name}_a" if use_a else name),
                verbose=False,
            )
        finally:
            if prev_arch is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch
    _EXT_CACHE[name] = ext
    return ext


def precompile_all(names: tuple[str, ...] | None = None) -> list[str]:
    """Precompile extensions before vLLM forks worker processes."""
    targets = names or tuple(
        k for k, (src, _, _, _) in _EXT_SPECS.items() if os.path.isfile(os.path.join(csrc_dir(), src))
    )
    for k in targets:
        load_ext(k)
    return list(targets)
