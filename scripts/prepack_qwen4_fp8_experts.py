#!/usr/bin/env python3
"""Parallel, crash-safe prepacker for Qwen/Qwen4-35B-A3B-FP8 experts (32B-aligned 3D safetensors)."""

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


def _find_fp8_snap(explicit: str | None) -> str:
    if explicit and os.path.isdir(explicit):
        return explicit
    cands = sorted(
        glob.glob(
            os.path.expanduser(
                "~/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/*"
            )
        )
    )
    if not cands:
        raise FileNotFoundError("Qwen/Qwen4-35B-A3B-FP8 snapshot not found")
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

    w13 = torch.empty((256, 1024, 2048), dtype=torch.float8_e4m3fn)
    w2 = torch.empty((256, 2048, 512), dtype=torch.float8_e4m3fn)
    s13 = torch.empty((256, 8, 16), dtype=torch.float32)
    s2 = torch.empty((256, 16, 4), dtype=torch.float32)

    for sf, items in by_shard.items():
        with safe_open(sf, framework="pt", device="cpu") as f:
            for eid, proj, kind, full_key in items:
                t = f.get_tensor(full_key)
                if proj == "gate_proj":
                    if kind == "weight":
                        w13[eid, :512, :] = t
                    else:
                        s13[eid, :4, :] = t.float()
                elif proj == "up_proj":
                    if kind == "weight":
                        w13[eid, 512:, :] = t
                    else:
                        s13[eid, 4:, :] = t.float()
                else:
                    if kind == "weight":
                        w2[eid] = t
                    else:
                        s2[eid] = t.float()

    tmp_path = out_dir / f".{tag}.safetensors.tmp.{os.getpid()}"
    try:
        save_file_aligned(
            {
                f"{prefix}.mlp.experts.w13_weight": w13,
                f"{prefix}.mlp.experts.w2_weight": w2,
                f"{prefix}.mlp.experts.w13_weight_scale_inv": s13,
                f"{prefix}.mlp.experts.w2_weight_scale_inv": s2,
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
    snap = _find_fp8_snap(sys.argv[1] if len(sys.argv) > 1 else None)
    out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "artifacts/qwen4-fp8-experts")
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = int(os.environ.get("SYLPH_PREPACK_WORKERS", str(min(6, os.cpu_count() or 2))))

    wm = json.load(open(os.path.join(snap, "model.safetensors.index.json")))["weight_map"]
    pat = re.compile(
        r"^(?P<prefix>(?:model\.language_model\.layers\.\d+|mtp\.layers\.\d+))\.mlp\.experts\.(?P<eid>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.(?P<kind>weight|weight_scale_inv)$"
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
        f"Prepacking {len(layers)} FP8 MoE layers from {snap} -> {out_dir} "
        f"(32B aligned, {workers} workers, crash-safe)...",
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
        f"DONE prepacking {len(layers)} FP8 MoE layers ({written} written) in {time.time() - t0:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
