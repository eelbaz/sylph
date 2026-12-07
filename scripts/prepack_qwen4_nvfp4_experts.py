#!/usr/bin/env python3
"""Parallel, crash-safe prepacker for RadixArk/Qwen4-35B-A3B-NVFP4 experts.

Produces 32B-aligned 3D safetensors with [up, gate] (gate_second=True) ordering
and CUTLASS/FlashInfer swizzled E4M3 group-16 block scales, enabling zero-copy
unified-memory mmap serving for BOTH Sylph M=1..16 dedup decode AND FlashInfer
CUTLASS M>16 prefill with 0.00 GiB GPU cudaMalloc for routed experts.
"""

from __future__ import annotations

import concurrent.futures
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

from sylph.aligned_safetensors import save_file_aligned


def _swizzle_blockscale_cpu(scale: torch.Tensor) -> torch.Tensor:
    """Exact CPU equivalent of vLLM's CUTLASS/FlashInfer `swizzle_blockscale`."""
    b, m, k = scale.shape
    assert m % 128 == 0 and k % 4 == 0
    return (
        scale.reshape(b, m // 128, 4, 32, k // 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(b, m, k)
    )


def _find_nvfp4_snap(explicit: str | None) -> str:
    if explicit and os.path.isdir(explicit):
        return explicit
    cands = sorted(
        glob.glob(
            os.path.expanduser(
                "~/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/*"
            )
        )
    )
    if not cands:
        raise FileNotFoundError("RadixArk/Qwen4-35B-A3B-NVFP4 snapshot not found")
    return cands[-1]


def _pack_one_layer(
    prefix: str, items_by_key: dict[tuple[int, str, str], str], out_dir: Path
) -> bool:
    tag = prefix.replace("model.language_model.", "").replace(".", "_")
    out_path = out_dir / f"{tag}.safetensors"
    if out_path.exists():
        return False

    by_shard: dict[str, list[tuple[int, str, str, str]]] = {}
    for (eid, proj, kind), sf in items_by_key.items():
        by_shard.setdefault(sf, []).append(
            (eid, proj, kind, f"{prefix}.mlp.experts.{eid}.{proj}.{kind}")
        )

    # Store [up, gate] (gate_second=True) to match FLASHINFER_CUTLASS in-place!
    w13 = torch.empty((256, 1024, 1024), dtype=torch.uint8)
    w2 = torch.empty((256, 2048, 256), dtype=torch.uint8)
    s13_lin = torch.empty((256, 1024, 128), dtype=torch.float8_e4m3fn)
    s2_lin = torch.empty((256, 2048, 32), dtype=torch.float8_e4m3fn)
    s13_2 = torch.ones((256,), dtype=torch.float32)
    s2_2 = torch.ones((256,), dtype=torch.float32)
    a13 = torch.zeros((256,), dtype=torch.float32)
    a2 = torch.zeros((256,), dtype=torch.float32)

    for sf, items in by_shard.items():
        with safe_open(sf, framework="pt", device="cpu") as f:
            for eid, proj, kind, full_key in items:
                t = f.get_tensor(full_key)
                if proj == "up_proj":
                    if kind == "weight":
                        w13[eid, :512, :] = t
                    elif kind == "weight_scale":
                        s13_lin[eid, :512, :] = t
                    elif kind == "weight_scale_2":
                        s13_2[eid] = t.float().reshape(())
                    elif kind == "input_scale":
                        a13[eid] = max(float(a13[eid].item()), float(t.float().reshape(()).item()))
                elif proj == "gate_proj":
                    if kind == "weight":
                        w13[eid, 512:, :] = t
                    elif kind == "weight_scale":
                        s13_lin[eid, 512:, :] = t
                    elif kind == "weight_scale_2":
                        s13_2[eid] = t.float().reshape(())
                    elif kind == "input_scale":
                        a13[eid] = max(float(a13[eid].item()), float(t.float().reshape(()).item()))
                else:
                    if kind == "weight":
                        w2[eid] = t
                    elif kind == "weight_scale":
                        s2_lin[eid] = t
                    elif kind == "weight_scale_2":
                        s2_2[eid] = t.float().reshape(())
                    elif kind == "input_scale":
                        a2[eid] = t.float().reshape(())

    # FlashInfer global activation scale = max across experts (matches amax_for_moe_activation_quant)
    a13_max = float(a13.max().item()) or 1.0
    a2_max = float(a2.max().item()) or 1.0
    a13_g = torch.full((256,), a13_max, dtype=torch.float32)
    a2_g = torch.full((256,), a2_max, dtype=torch.float32)

    s13_swiz = _swizzle_blockscale_cpu(s13_lin)
    s2_swiz = _swizzle_blockscale_cpu(s2_lin)

    tmp_path = out_dir / f".{tag}.safetensors.tmp.{os.getpid()}"
    try:
        save_file_aligned(
            {
                f"{prefix}.mlp.experts.w13_weight": w13,
                f"{prefix}.mlp.experts.w2_weight": w2,
                f"{prefix}.mlp.experts.w13_weight_scale": s13_swiz,
                f"{prefix}.mlp.experts.w2_weight_scale": s2_swiz,
                f"{prefix}.mlp.experts.w13_weight_scale_2": s13_2,
                f"{prefix}.mlp.experts.w2_weight_scale_2": s2_2,
                f"{prefix}.mlp.experts.w13_input_scale": a13_g,
                f"{prefix}.mlp.experts.w2_input_scale": a2_g,
            },
            tmp_path,
            alignment=32,
        )
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return True


def main() -> None:
    snap = _find_nvfp4_snap(sys.argv[1] if len(sys.argv) > 1 else None)
    out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "artifacts/qwen4-nvfp4-experts")
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = int(os.environ.get("SYLPH_PREPACK_WORKERS", str(min(6, os.cpu_count() or 2))))

    wm = json.load(open(os.path.join(snap, "model.safetensors.index.json")))["weight_map"]
    pat = re.compile(
        r"^(?P<prefix>model\.language_model\.layers\.\d+)\.mlp\.experts\.(?P<eid>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.(?P<kind>weight|weight_scale|weight_scale_2|input_scale)$"
    )
    layers: dict[str, dict[tuple[int, str, str], str]] = {}
    for k, sf in wm.items():
        m = pat.match(k)
        if m:
            layers.setdefault(m.group("prefix"), {})[
                (int(m.group("eid")), m.group("proj"), m.group("kind"))
            ] = os.path.join(snap, sf)

    t0 = time.time()
    print(
        f"Prepacking {len(layers)} NVFP4 MoE layers from {snap} -> {out_dir} "
        f"(32B aligned, CUTLASS swizzled, {workers} workers, crash-safe)...",
        flush=True,
    )
    written = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [
            pool.submit(_pack_one_layer, prefix, layers[prefix], out_dir)
            for prefix in sorted(layers)
        ]
        for fut in concurrent.futures.as_completed(futs):
            if fut.result():
                written += 1
    print(
        f"DONE prepacking {len(layers)} NVFP4 MoE layers ({written} written) in {time.time() - t0:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
