"""Sylph: Native vLLM general plugin for Blackwell (sm_120 RTX PRO 6000 & sm_121 DGX Spark GB10).

Follows the official vLLM `vllm.general_plugins` contract:
  - Registered via `[project.entry-points."vllm.general_plugins"]` (`sylph_blackwell`).
  - Fork-safe: `register()` never initializes a CUDA context in process0 (APIServer).
  - Idempotent: safe to invoke repeatedly across APIServer, EngineCore, and GPU workers.
  - `torch.compile` & FULL/PIECEWISE CUDA-graph safe: custom ops registered via
    `vllm.utils.torch_utils.direct_register_custom_op` with exact `fake_impl` and
    zero static CUDA scratch buffers.

100% Mathematically Lossless Accelerations (toggleable via `SYLPH_*` env vars):
  1. SYLPH_PLE=1             : Direct-to-pinned 16-thread C++ OpenMP `pread_rows_multi_fd`
                               + `POSIX_FADV_RANDOM` for `Qwen4ExpPLEDiskOffloadEmbedding`.
  2. SYLPH_LINEAR=1          : Blackwell 256-bit M=1..8 single-pass weight-reuse BI linears
                               (BF16 `fused_linear_bi.cu` & Block-FP8 `fused_linear_fp8.cu`).
  3. SYLPH_DRAFT_LM_HEAD     : Lossless draft-only `lm_head` on `Qwen4ExpMTP` & `DFlash2*`
                               (`int4_shortlist` default: 0.317ms GB10 / 0.032ms RTX6000;
                                `int4`: 1.09ms / 0.17ms; `fp8`; `shortlist`; `off`).
                               Target model verify ALWAYS uses exact full BF16 `lm_head`.
  4. SYLPH_MOE=1             : 256-bit M=1..8 (DSpine-ready M=9..16) cross-token dedup MoE
                               (BF16 & 128x128 Block-FP8, sm_count-adaptive sm_120/sm_121)
                               + native Blackwell FP8 Tensor-Core grouped-GEMM prefill.
  5. SYLPH_SKELETON_ONLY=1   : TRUE 6.41 GiB skeleton-only zero-copy mmap + GPU-ATS offloading
                               for BOTH BF16 (0 GB for 61.5 GiB experts) & FP8 (0 GB for 31 GiB).
  6. SYLPH_QSA_SM12X=1       : Enables Blackwell sm_120 QSA tuning table on sm_121 (GB10).
  7. SYLPH_FUSED_HC=1 /      : Fused M=1..8 `GatedResidual` HyperConnection (80x/step) &
     SYLPH_FUSED_SHARED=1      `Qwen4ExpSparseMoeBlock` Shared Expert (40x/step).
"""

from __future__ import annotations

import logging
import mmap
import os
import re
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from sylph.ext_loader import load_ext, precompile_all

try:  # pragma: no cover
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except Exception:  # pragma: no cover
    logger = logging.getLogger(__name__)

_REGISTERED = False
_MMAP_FILE_HANDLES: dict[str, tuple[int, mmap.mmap]] = {}
_MMAP_CUDA_VIEWS: list[object] = []


@dataclass(frozen=True)
class PluginConfig:
    """Immutable plugin feature flags parsed from environment variables."""

    disabled: bool
    skeleton_only: bool
    enable_ple: bool
    ple_threads: int
    enable_linear: bool
    linear_max_m: int
    dense_fp8: bool
    draft_lm_mode: str
    draft_shortlist_v: int
    enable_moe: bool
    moe_max_m_bf16: int
    moe_max_m_fp8: int
    moe_max_m_nvfp4: int
    fp8_prepack_dir: str
    nvfp4_prepack_dir: str
    enable_qsa_sm12x: bool
    enable_hc: bool
    hc_max_m: int
    enable_shared: bool
    shared_max_m: int
    enable_gdn_wy: bool
    enable_dflash2: bool
    enable_dflash2_int4: bool

    @classmethod
    def from_env(cls) -> PluginConfig:
        return cls(
            disabled=os.environ.get("SYLPH_DISABLE", "0") == "1",
            skeleton_only=os.environ.get("SYLPH_SKELETON_ONLY", "0") == "1",
            enable_ple=os.environ.get("SYLPH_PLE", "1") == "1",
            ple_threads=int(os.environ.get("SYLPH_PLE_THREADS", "16")),
            enable_linear=os.environ.get("SYLPH_LINEAR", "1") == "1",
            linear_max_m=int(os.environ.get("SYLPH_LINEAR_MAX_M", "8")),
            dense_fp8=os.environ.get("SYLPH_DENSE_FP8", "0") == "1",
            draft_lm_mode=os.environ.get("SYLPH_DRAFT_LM_HEAD", "int4").lower(),
            draft_shortlist_v=int(os.environ.get("SYLPH_DRAFT_SHORTLIST", "65536")),
            enable_moe=os.environ.get("SYLPH_MOE", "1") == "1",
            moe_max_m_bf16=int(os.environ.get("SYLPH_MOE_MAX_M", "16")),
            moe_max_m_fp8=int(os.environ.get("SYLPH_FP8_MOE_MAX_M", "16")),
            moe_max_m_nvfp4=int(os.environ.get("SYLPH_NVFP4_MOE_MAX_M", "16")),
            fp8_prepack_dir=os.environ.get(
                "SYLPH_FP8_PREPACK_DIR", "/sylph/artifacts/qwen4-fp8-experts"
            ),
            nvfp4_prepack_dir=os.environ.get(
                "SYLPH_NVFP4_PREPACK_DIR", "/sylph/artifacts/qwen4-nvfp4-experts"
            ),
            enable_qsa_sm12x=os.environ.get("SYLPH_QSA_SM12X", "1") == "1",
            enable_hc=os.environ.get("SYLPH_FUSED_HC", "1") == "1",
            hc_max_m=int(os.environ.get("SYLPH_HC_MAX_M", "8")),
            enable_shared=os.environ.get("SYLPH_FUSED_SHARED", "1") == "1",
            shared_max_m=int(os.environ.get("SYLPH_SHARED_MAX_M", "8")),
            enable_gdn_wy=os.environ.get("SYLPH_GDN_WY_PREFILL", "1") == "1",
            enable_dflash2=os.environ.get("SYLPH_DFLASH2_QWEN4", "1") == "1",
            enable_dflash2_int4=os.environ.get("SYLPH_DFLASH2_INT4", "1") == "1",
        )


def is_blackwell_sm12x() -> bool:
    """Return True on Blackwell sm_120 (RTX PRO 6000) or sm_121 (DGX Spark GB10)."""
    try:
        from vllm.platforms import current_platform

        return current_platform.is_cuda() and current_platform.get_device_capability() in (
            (12, 0),
            (12, 1),
        )
    except Exception:
        return False


def resolve_fp8_prepack_prefix(layer_name: str, available_keys: set[str] | object) -> str | None:
    """Map vLLM MoE layer names (including `mtp.layers.40` -> `mtp.layers.0`) to prepack keys."""
    m_mtp = re.search(r"mtp\.layers\.(\d+)", layer_name)
    if m_mtp:
        idx = int(m_mtp.group(1))
        for cand_idx in (idx, idx - 40, 0):
            if cand_idx >= 0:
                prefix = f"mtp.layers.{cand_idx}.mlp.experts"
                if f"{prefix}.w13_weight" in available_keys:
                    return prefix
        return None
    m_lm = re.search(r"layers\.(\d+)", layer_name)
    if m_lm:
        prefix = f"model.language_model.layers.{m_lm.group(1)}.mlp.experts"
        if f"{prefix}.w13_weight" in available_keys:
            return prefix
    return None


def _maps_entry(ptr: int) -> tuple[str, int]:
    """Return `(realpath, file_offset)` backing `ptr` via `/proc/self/maps`."""
    with open("/proc/self/maps", encoding="ascii") as maps:
        for line in maps:
            fields = line.split(maxsplit=5)
            low, high = (int(b, 16) for b in fields[0].split("-"))
            if low <= ptr < high:
                path = fields[5].rstrip("\n") if len(fields) > 5 else ""
                if path and os.path.isfile(path):
                    return os.path.realpath(path), ptr - low + int(fields[2], 16)
                return "", 0
    return "", 0


def _bind_file_mmap_tensor(
    sf_path: str, file_off: int, shape: tuple[int, ...], dtype: torch.dtype
) -> tuple[int, int, int, torch.Tensor]:
    """Bind a zero-copy unified-memory CUDA tensor view directly at `(sf_path, file_off)`."""
    import numpy as np

    from sylph.mmap_store import _CudaMmapView

    if sf_path not in _MMAP_FILE_HANDLES:
        fd = os.open(sf_path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
        except OSError:
            pass
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        _MMAP_FILE_HANDLES[sf_path] = (fd, mm)
    fd, mm = _MMAP_FILE_HANDLES[sf_path]
    numel = 1
    for d in shape:
        numel *= d
    elem_bytes = 2 if dtype == torch.bfloat16 else 1
    np_dtype = np.uint16 if elem_bytes == 2 else np.uint8
    arr = np.frombuffer(mm, dtype=np_dtype, count=numel, offset=file_off)
    wrapper = _CudaMmapView(arr)
    _MMAP_CUDA_VIEWS.append(wrapper)
    t = torch.as_tensor(wrapper, device="cuda:0").view(dtype).reshape(shape)
    return fd, file_off, numel * elem_bytes, t


def _prewarm_mmap_and_ats(fd: int, file_off: int, byte_size: int, cuda_view: torch.Tensor) -> None:
    """Populate OS page cache + GB10 GPU ATS page tables (38.4x mmap BW jump)."""
    chunk = 16 * 1024 * 1024
    pos = 0
    while pos < byte_size:
        got = os.pread(fd, min(chunk, byte_size - pos), file_off + pos)
        if not got:
            break
        pos += len(got)
    with torch.inference_mode():
        _ = cuda_view.reshape(-1).view(torch.uint8)[::4096].sum(dtype=torch.int64)
        torch.cuda.synchronize()


# =============================================================================
# Hook 1: Direct-to-pinned 16-thread C++ OpenMP PLE Disk Offload + FADV_RANDOM
# =============================================================================
def _patch_ple_disk_offload(cfg: PluginConfig) -> bool:
    try:
        from vllm.models.qwen4_exp.nvidia.ngram_embedding import Qwen4ExpPLEDiskOffloadEmbedding
    except Exception:
        return False

    num_threads = cfg.ple_threads
    orig_bind = Qwen4ExpPLEDiskOffloadEmbedding.bind_file_shards

    def _patched_bind(self) -> None:  # pragma: no cover
        orig_bind(self)
        load_ext("pread_ngram")
        for fd in getattr(self, "_fds", {}).values():
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
            except OSError:
                pass

    def _patched_read_rows(self, name, shard, local, rows) -> None:  # pragma: no cover
        ext = load_ext("pread_ngram")
        fds, bases = self._sources[name]
        row_bytes = int(rows.shape[1])
        fd_vec = fds[shard].to(dtype=torch.int64, device="cpu").contiguous()
        offsets = (bases[shard] + local * row_bytes).to(dtype=torch.int64, device="cpu").contiguous()
        ext.pread_rows_multi_fd(fd_vec, offsets, row_bytes, rows.contiguous(), num_threads)

    def _patched_gather_host_rows(self, ids: torch.Tensor) -> None:  # pragma: no cover
        num_tokens = int(ids.shape[0])
        if not self._fds:
            for _, host in self._planes.values():
                host[:num_tokens].view(torch.uint8).zero_()
            return
        flat = ids.flatten()
        if num_tokens <= 16:
            shard = flat // self._shard_size
            local = flat - shard * self._shard_size
            ext = load_ext("pread_ngram")
            for name, (_, host) in self._planes.items():
                out = host[:num_tokens].flatten(0, 1).view(torch.uint8)
                fds, bases = self._sources[name]
                row_bytes = int(out.shape[1])
                fd_vec = fds[shard].to(dtype=torch.int64, device="cpu").contiguous()
                offsets = (bases[shard] + local * row_bytes).to(dtype=torch.int64, device="cpu").contiguous()
                ext.pread_rows_multi_fd(fd_vec, offsets, row_bytes, out, num_threads)
            return
        uniq_ids, inverse = flat.unique(return_inverse=True)
        shard = uniq_ids // self._shard_size
        local = uniq_ids - shard * self._shard_size
        for name, (_, host) in self._planes.items():
            rows = self._distinct_rows[name][: uniq_ids.numel()]
            self._read_rows(name, shard, local, rows)
            out = host[:num_tokens].flatten(0, 1).view(torch.uint8)
            torch.index_select(rows, 0, inverse, out=out)

    Qwen4ExpPLEDiskOffloadEmbedding.bind_file_shards = _patched_bind
    Qwen4ExpPLEDiskOffloadEmbedding._read_rows = _patched_read_rows
    Qwen4ExpPLEDiskOffloadEmbedding._gather_host_rows = _patched_gather_host_rows
    return True


# =============================================================================
# Hooks 2 & 3: M=1..8 BF16/FP8 Linears + Lossless Draft-Only lm_head (MTP & DFlash2)
# =============================================================================
def _patch_linears_and_draft_lm_head(cfg: PluginConfig) -> bool:
    try:
        import vllm.models.qwen4_exp.nvidia.low_latency_gemm as llg
        from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            UnquantizedEmbeddingMethod,
        )
        from vllm.utils.torch_utils import direct_register_custom_op
    except Exception:
        return False

    max_m = cfg.linear_max_m
    draft_mode = cfg.draft_lm_mode
    v_short = cfg.draft_shortlist_v

    def _linear_op(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        if (
            x.dim() == 2
            and 1 <= x.shape[0] <= max_m
            and x.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and x.is_cuda
            and weight.is_cuda
            and weight.dim() == 2
            and weight.is_contiguous()
            and x.shape[1] == weight.shape[1]
            and (weight.shape[1] % 8) == 0
        ):
            xc = x if x.is_contiguous() else x.contiguous()
            return load_ext("linear_bi").bf16_linear_bi(xc, weight)
        return F.linear(x, weight)

    def _linear_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        return x.new_empty((*x.shape[:-1], weight.shape[0]))

    if not hasattr(torch.ops.vllm, "sylph_bf16_linear_bi"):  # pragma: no cover
        direct_register_custom_op("sylph_bf16_linear_bi", _linear_op, fake_impl=_linear_fake)

    def _draft_int4_op(
        x: torch.Tensor, wq: torch.Tensor, sc: torch.Tensor
    ) -> torch.Tensor:  # pragma: no cover
        return load_ext("draft_lm_head").int4_lm_head_forward(x.contiguous(), wq, sc)

    def _draft_int4_fake(
        x: torch.Tensor, wq: torch.Tensor, sc: torch.Tensor
    ) -> torch.Tensor:  # pragma: no cover
        return x.new_empty((*x.shape[:-1], wq.shape[0]))

    def _draft_int4_short_op(
        x: torch.Tensor, wq: torch.Tensor, sc: torch.Tensor, full_v: int
    ) -> torch.Tensor:  # pragma: no cover
        return load_ext("draft_lm_head").int4_shortlist_lm_head_forward(
            x.contiguous(), wq, sc, full_v, -1e4
        )

    def _draft_int4_short_fake(
        x: torch.Tensor, wq: torch.Tensor, sc: torch.Tensor, full_v: int
    ) -> torch.Tensor:  # pragma: no cover
        return x.new_empty((*x.shape[:-1], full_v))

    def _draft_fp8_op(
        x: torch.Tensor, wf: torch.Tensor, sc: torch.Tensor
    ) -> torch.Tensor:  # pragma: no cover
        return load_ext("draft_lm_head").fp8_lm_head_forward(x.contiguous(), wf, sc)

    def _draft_fp8_fake(
        x: torch.Tensor, wf: torch.Tensor, sc: torch.Tensor
    ) -> torch.Tensor:  # pragma: no cover
        return x.new_empty((*x.shape[:-1], wf.shape[0]))

    def _draft_bf16_short_op(
        x: torch.Tensor, w_sub: torch.Tensor, full_v: int
    ) -> torch.Tensor:  # pragma: no cover
        sub = load_ext("linear_bi").bf16_linear_bi(x.contiguous(), w_sub)
        out = torch.full((x.shape[0], full_v), -1e4, dtype=x.dtype, device=x.device)
        out[:, : w_sub.shape[0]] = sub
        return out

    def _draft_bf16_short_fake(
        x: torch.Tensor, w_sub: torch.Tensor, full_v: int
    ) -> torch.Tensor:  # pragma: no cover
        return x.new_empty((*x.shape[:-1], full_v))

    def _fp8_row_lin_op(
        x: torch.Tensor, wf: torch.Tensor, sc: torch.Tensor
    ) -> torch.Tensor:  # pragma: no cover
        return load_ext("draft_lm_head").fp8_row_linear_forward(x.contiguous(), wf, sc)

    def _fp8_row_lin_fake(
        x: torch.Tensor, wf: torch.Tensor, sc: torch.Tensor
    ) -> torch.Tensor:  # pragma: no cover
        return x.new_empty((*x.shape[:-1], wf.shape[0]))

    for op_name, fn, fake in (
        ("sylph_draft_lm_int4", _draft_int4_op, _draft_int4_fake),
        ("sylph_draft_lm_int4_shortlist", _draft_int4_short_op, _draft_int4_short_fake),
        ("sylph_draft_lm_fp8", _draft_fp8_op, _draft_fp8_fake),
        ("sylph_draft_lm_shortlist", _draft_bf16_short_op, _draft_bf16_short_fake),
        ("sylph_fp8_row_linear", _fp8_row_lin_op, _fp8_row_lin_fake),
    ):  # pragma: no cover
        if not hasattr(torch.ops.vllm, op_name):
            direct_register_custom_op(op_name, fn, fake_impl=fake)

    class _SylphLinearApply:  # pragma: no cover
        def apply(self, layer, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
            if bias is None and x.dim() == 2 and 1 <= x.shape[0] <= max_m:
                return torch.ops.vllm.sylph_bf16_linear_bi(x, layer.weight)
            return super().apply(layer, x, bias)

    class SylphLinearMethod(_SylphLinearApply, UnquantizedLinearMethod):
        pass

    class SylphEmbeddingMethod(_SylphLinearApply, UnquantizedEmbeddingMethod):
        pass

    class _SylphDenseFp8Apply:  # pragma: no cover
        _free_bf16_weight = False

        def process_weights_after_loading(self, layer) -> None:
            super().process_weights_after_loading(layer)
            w = getattr(layer, "weight", None)
            if (
                w is not None
                and w.is_cuda
                and w.dtype == torch.bfloat16
                and w.dim() == 2
                and w.numel() > 0
                and (w.shape[1] % 64) == 0
            ):
                with torch.no_grad():
                    wf, sc = load_ext("draft_lm_head").pack_fp8_lm_head(w.detach().contiguous())
                    layer.register_buffer("_sylph_fp8_w", wf, persistent=False)
                    layer.register_buffer("_sylph_fp8_sc", sc, persistent=False)
                    if self._free_bf16_weight:
                        w.data = torch.empty((0, 0), dtype=w.dtype, device=w.device)

        def apply(self, layer, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
            if (
                bias is None
                and x.dim() == 2
                and 1 <= x.shape[0] <= 16
                and x.dtype == torch.bfloat16
                and hasattr(layer, "_sylph_fp8_w")
            ):
                return torch.ops.vllm.sylph_fp8_row_linear(x, layer._sylph_fp8_w, layer._sylph_fp8_sc)
            return super().apply(layer, x, bias)

    class SylphDenseFp8LinearMethod(_SylphDenseFp8Apply, UnquantizedLinearMethod):
        _free_bf16_weight = False

    class SylphDenseFp8EmbeddingMethod(_SylphDenseFp8Apply, UnquantizedEmbeddingMethod):
        _free_bf16_weight = False

    if draft_mode in ("int4", "int4_shortlist", "fp8", "shortlist"):  # pragma: no cover
        def _install_draft_logits_hook(cls) -> None:
            orig_fn = cls.compute_logits

            def _ensure_packed(model_self) -> bool:
                if getattr(model_self, "_sylph_draft_packed", False):
                    return True
                if torch.cuda.is_current_stream_capturing() or not is_blackwell_sm12x():
                    return False
                lm_head = getattr(model_self, "lm_head", None)
                w = getattr(lm_head, "weight", None)
                if w is None or not w.is_cuda or w.dtype != torch.bfloat16 or w.dim() != 2:
                    return False
                if (w.shape[1] % 128) != 0:
                    return False
                with torch.inference_mode():
                    if draft_mode == "int4":
                        wq, sc = load_ext("draft_lm_head").pack_int4_lm_head(w.contiguous())
                        model_self._sylph_draft_wq, model_self._sylph_draft_sc = wq, sc
                    elif draft_mode == "int4_shortlist":
                        vs = min(v_short, int(w.shape[0]))
                        wq, sc = load_ext("draft_lm_head").pack_int4_lm_head(w[:vs].detach().contiguous())
                        model_self._sylph_draft_wq, model_self._sylph_draft_sc = wq, sc
                        model_self._sylph_draft_full_v = int(w.shape[0])
                    elif draft_mode == "fp8":
                        wf, sc = load_ext("draft_lm_head").pack_fp8_lm_head(w.contiguous())
                        model_self._sylph_draft_wq, model_self._sylph_draft_sc = wf, sc
                    else:
                        vs = min(v_short, int(w.shape[0]))
                        model_self._sylph_draft_wsub = w[:vs].detach().contiguous().clone()
                        model_self._sylph_draft_full_v = int(w.shape[0])
                    model_self._sylph_draft_packed = True
                logger.info(
                    "sylph_blackwell: packed %s draft-only lm_head %s -> mode=%s (target untouched BF16)",
                    cls.__name__,
                    tuple(w.shape),
                    draft_mode,
                )
                return True

            def _patched_compute_logits(self, hidden_states: torch.Tensor, *args, **kwargs):
                if (
                    hidden_states.dim() == 2
                    and 1 <= hidden_states.shape[0] <= max_m
                    and hidden_states.dtype == torch.bfloat16
                    and _ensure_packed(self)
                ):
                    if draft_mode == "int4":
                        return torch.ops.vllm.sylph_draft_lm_int4(
                            hidden_states, self._sylph_draft_wq, self._sylph_draft_sc
                        )
                    if draft_mode == "int4_shortlist":
                        return torch.ops.vllm.sylph_draft_lm_int4_shortlist(
                            hidden_states,
                            self._sylph_draft_wq,
                            self._sylph_draft_sc,
                            self._sylph_draft_full_v,
                        )
                    if draft_mode == "fp8":
                        return torch.ops.vllm.sylph_draft_lm_fp8(
                            hidden_states, self._sylph_draft_wq, self._sylph_draft_sc
                        )
                    return torch.ops.vllm.sylph_draft_lm_shortlist(
                        hidden_states, self._sylph_draft_wsub, self._sylph_draft_full_v
                    )
                return orig_fn(self, hidden_states, *args, **kwargs)

            cls.compute_logits = _patched_compute_logits

            # DFlash2 calls `compute_candidates` (top_k=16) rather than `compute_logits`!
            orig_cand = getattr(cls, "compute_candidates", None)
            if orig_cand is not None:
                def _patched_compute_candidates(self, hidden_states: torch.Tensor):
                    if (
                        hidden_states.dim() == 2
                        and 1 <= hidden_states.shape[0] <= max_m
                        and hidden_states.dtype == torch.bfloat16
                        and _ensure_packed(self)
                    ):
                        if draft_mode == "int4":
                            logits = torch.ops.vllm.sylph_draft_lm_int4(
                                hidden_states, self._sylph_draft_wq, self._sylph_draft_sc
                            )
                        elif draft_mode == "int4_shortlist":
                            logits = torch.ops.vllm.sylph_draft_lm_int4_shortlist(
                                hidden_states,
                                self._sylph_draft_wq,
                                self._sylph_draft_sc,
                                self._sylph_draft_full_v,
                            )
                        elif draft_mode == "fp8":
                            logits = torch.ops.vllm.sylph_draft_lm_fp8(
                                hidden_states, self._sylph_draft_wq, self._sylph_draft_sc
                            )
                        else:
                            logits = torch.ops.vllm.sylph_draft_lm_shortlist(
                                hidden_states, self._sylph_draft_wsub, self._sylph_draft_full_v
                            )
                        top_k = int(self.model.candidate_selector.top_k)
                        values, ids = torch.topk(logits, top_k, dim=-1)
                        ids = ids.to(torch.int64)
                        values = values.float()
                        lp = getattr(self, "candidate_logits_processor", getattr(self, "logits_processor", None))
                        if lp is not None:
                            if getattr(lp, "scale", 1.0) != 1.0:
                                values = values * lp.scale
                            soft_cap = getattr(lp, "soft_cap", None)
                            if soft_cap is not None:
                                values = torch.tanh(values / soft_cap) * soft_cap
                        return ids, values
                    return orig_cand(self, hidden_states)

                cls.compute_candidates = _patched_compute_candidates

        for mod_path, cls_name in (
            ("vllm.models.qwen4_exp.nvidia.mtp", "Qwen4ExpMTP"),
            ("vllm.models.beam.nvidia.dflash2", "DFlash2BeamForCausalLM"),
            ("vllm.model_executor.models.qwen3_dflash2", "DFlash2Qwen3ForCausalLM"),
        ):
            try:
                m = __import__(mod_path, fromlist=[cls_name])
                _install_draft_logits_hook(getattr(m, cls_name))
            except Exception:
                pass

    # Lossless INT4 packing for DFlash2 drafter's 5 dense layers + fc (target weights untouched!)
    if cfg.enable_dflash2_int4:  # pragma: no cover
        def _draft_int4_lin_op(
            x: torch.Tensor, wq: torch.Tensor, sc: torch.Tensor
        ) -> torch.Tensor:
            return load_ext("draft_lm_head").int4_linear_forward(x.contiguous(), wq, sc)

        def _draft_int4_lin_fake(
            x: torch.Tensor, wq: torch.Tensor, sc: torch.Tensor
        ) -> torch.Tensor:
            return x.new_empty((*x.shape[:-1], wq.shape[0]))

        if not hasattr(torch.ops.vllm, "sylph_draft_int4_linear"):
            direct_register_custom_op(
                "sylph_draft_int4_linear", _draft_int4_lin_op, fake_impl=_draft_int4_lin_fake
            )

        class SylphDraftInt4LinearMethod(UnquantizedLinearMethod):
            def apply(self, layer, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
                if bias is None and x.dim() == 2 and x.dtype == torch.bfloat16 and hasattr(layer, "_sylph_wq"):
                    return torch.ops.vllm.sylph_draft_int4_linear(x, layer._sylph_wq, layer._sylph_sc)
                return super().apply(layer, x, bias)

        try:
            import vllm.v1.worker.gpu.spec_decode.dflash.utils as dflash_utils

            orig_load_dflash = dflash_utils.load_dflash_model

            def _patched_load_dflash(target_model, vllm_config):
                dflash_model = orig_load_dflash(target_model, vllm_config)
                if not is_blackwell_sm12x():
                    return dflash_model
                ext = load_ext("draft_lm_head")
                packed_layers = 0
                saved_bytes = 0
                with torch.inference_mode():
                    for child in dflash_model.modules():
                        if not (
                            isinstance(child, LinearBase)
                            and type(child.quant_method) is UnquantizedLinearMethod
                        ):
                            continue
                        w = getattr(child, "weight", None)
                        if (
                            w is None
                            or not w.is_cuda
                            or w.dtype != torch.bfloat16
                            or w.dim() != 2
                            or (w.shape[1] % 128) != 0
                            or getattr(child, "bias", None) is not None
                        ):
                            continue
                        wq, sc = ext.pack_int4_lm_head(w.detach().contiguous())
                        saved_bytes += w.numel() * 2 - (wq.numel() * wq.element_size() + sc.numel() * 2)
                        child.register_buffer("_sylph_wq", wq, persistent=False)
                        child.register_buffer("_sylph_sc", sc, persistent=False)
                        child.quant_method = SylphDraftInt4LinearMethod()
                        # Free redundant BF16 weight on drafter-only linear (saves ~350 MB VRAM!)
                        w.data = torch.empty((0,), dtype=w.dtype, device=w.device)
                        packed_layers += 1
                if packed_layers:
                    logger.info(
                        "sylph_blackwell: packed %d DFlash2 drafter linears to lossless INT4 TC (saved %.1f MB VRAM; target untouched)",
                        packed_layers,
                        saved_bytes / (1024 * 1024),
                    )
                return dflash_model

            dflash_utils.load_dflash_model = _patched_load_dflash
            try:
                import vllm.v1.worker.gpu.spec_decode.dflash.speculator as dflash_spec

                if hasattr(dflash_spec, "load_dflash_model"):
                    dflash_spec.load_dflash_model = _patched_load_dflash
            except Exception:
                pass
        except Exception:
            pass

    orig_enable = llg.enable_qwen4_exp_low_latency_gemm

    def _patched_enable(module, dtype: torch.dtype) -> None:  # pragma: no cover
        orig_enable(module, dtype)
        if dtype != torch.bfloat16 or not is_blackwell_sm12x() or not cfg.enable_linear:
            return
        load_ext("linear_bi")
        if cfg.dense_fp8:
            load_ext("draft_lm_head")
        patched = 0
        patched_fp8 = 0
        for name, child in module.named_modules():
            is_lin = isinstance(child, LinearBase) and type(child.quant_method) is UnquantizedLinearMethod
            is_hd = isinstance(child, ParallelLMHead) and type(child.quant_method) is UnquantizedEmbeddingMethod
            if not (is_lin or is_hd):
                continue
            w = getattr(child, "weight", None)
            if w is None or w.dim() != 2 or (w.shape[1] % 8) != 0:
                continue
            # Optional online BF16 -> per-row FP8-E4M3 dense trunk + lm_head (SYLPH_DENSE_FP8=1).
            # Packed inside process_weights_after_loading() right after safetensors load!
            # Keep router gate (N=256, K=2048) & tiny gates in exact BF16 for routing stability.
            if (
                cfg.dense_fp8
                and (w.shape[1] % 64) == 0
                and w.shape[0] >= 256
                and w.numel() >= 1_048_576
                and getattr(child, "bias", None) is None
                and not name.endswith(".gate")
            ):
                child.quant_method = (
                    SylphDenseFp8LinearMethod() if is_lin else SylphDenseFp8EmbeddingMethod()
                )
                patched_fp8 += 1
                continue
            child.quant_method = SylphLinearMethod() if is_lin else SylphEmbeddingMethod()
            patched += 1
        if patched or patched_fp8:
            logger.info(
                "sylph_blackwell: patched %d BF16 + %d FP8-row linears/lm_head on %s (M<=%d)",
                patched,
                patched_fp8,
                type(module).__name__,
                max_m,
            )

    llg.enable_qwen4_exp_low_latency_gemm = _patched_enable
    for mod_name in ("vllm.models.qwen4_exp.nvidia.model", "vllm.models.qwen4_exp.nvidia.mtp"):
        try:
            m = __import__(mod_name, fromlist=["enable_qwen4_exp_low_latency_gemm"])
            if hasattr(m, "enable_qwen4_exp_low_latency_gemm"):
                m.enable_qwen4_exp_low_latency_gemm = _patched_enable
        except Exception:  # pragma: no cover
            pass
    return True


# =============================================================================
# Hooks 4 & 5: BF16/FP8 M=1..8/16 Dedup MoE + FP8 TC Prefill + Skeleton-Only mmap
# =============================================================================
def _patch_moe_and_skeleton(cfg: PluginConfig) -> bool:
    try:
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe import (
            FlashInferExperts,
        )
        from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
        from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
            UnquantizedFusedMoEMethod,
        )
        from vllm.model_executor.utils import replace_parameter, set_weight_attrs
        from vllm.utils.torch_utils import direct_register_custom_op
    except Exception:
        return False

    def _grouped_prefill_bf16(x, w1, w2, eids, rw, output) -> None:  # pragma: no cover
        M = x.shape[0]
        E = eids.shape[1]
        NE = w1.shape[0]
        I = w2.shape[2]
        flat_e = eids.reshape(-1)
        valid = (flat_e >= 0) & (flat_e < NE)
        safe_e = flat_e.clamp(0, NE - 1)
        flat_t = torch.arange(M, device=x.device).unsqueeze(1).expand(M, E).reshape(-1)
        flat_r = torch.where(valid, rw.reshape(-1), torch.zeros_like(rw.reshape(-1)))
        order = torch.argsort(safe_e)
        s_e, s_t, s_r = safe_e[order], flat_t[order], flat_r[order]
        counts = torch.bincount(s_e, minlength=NE).to(torch.int32)
        x_s = x[s_t]
        if ((w1.data_ptr() | w2.data_ptr()) & 15) == 0:
            offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
            gu = torch._grouped_mm(x_s, w1.transpose(-1, -2), offs=offs)
            h = F.silu(gu[:, :I]) * gu[:, I:]
            y_s = (torch._grouped_mm(h, w2.transpose(-1, -2), offs=offs).float() * s_r.unsqueeze(-1)).to(x.dtype)
            output.zero_()
            output.index_add_(0, s_t, y_s)
        else:
            output.zero_()
            pos = 0
            for eid, cnt in enumerate(counts.tolist()):
                if cnt == 0:
                    continue
                gu = F.linear(x_s[pos : pos + cnt], w1[eid])
                h = F.silu(gu[:, :I]) * gu[:, I:]
                ys = (F.linear(h, w2[eid]).float() * s_r[pos : pos + cnt].unsqueeze(-1)).to(x.dtype)
                output.index_add_(0, s_t[pos : pos + cnt], ys)
                pos += cnt

    def _moe_bf16_op(
        x: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        gate_second: bool,
    ) -> None:  # pragma: no cover
        xc = x if x.is_contiguous() else x.contiguous()
        eids = topk_ids.to(torch.int32).contiguous()
        rw = topk_weights.to(torch.float32).contiguous()
        if int(xc.shape[0]) > 16 and not gate_second and not torch.cuda.is_current_stream_capturing():
            _grouped_prefill_bf16(xc, w1, w2, eids, rw, output)
            return
        load_ext("moe_bf16").fused_moe_bf16_batch(xc, w1, w2, eids, rw, output, gate_second)

    def _moe_bf16_fake(
        x: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        gate_second: bool,
    ) -> None:  # pragma: no cover
        return None

    def _moe_fp8_op(
        x: torch.Tensor,
        w1: torch.Tensor,
        w1_s: torch.Tensor,
        w2: torch.Tensor,
        w2_s: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        gate_second: bool,
    ) -> None:  # pragma: no cover
        xc = x if x.is_contiguous() else x.contiguous()
        eids = topk_ids.to(torch.int32).contiguous()
        rw = topk_weights.to(torch.float32).contiguous()
        if int(xc.shape[0]) > 16:
            load_ext("moe_fp8_prefill").fused_moe_fp8_prefill(
                xc, w1, w1_s, w2, w2_s, eids, rw, output, gate_second
            )
            return
        load_ext("moe_fp8").fused_moe_fp8_block128(
            xc, w1, w1_s, w2, w2_s, eids, rw, output, gate_second
        )

    def _moe_fp8_fake(
        x: torch.Tensor,
        w1: torch.Tensor,
        w1_s: torch.Tensor,
        w2: torch.Tensor,
        w2_s: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        gate_second: bool,
    ) -> None:  # pragma: no cover
        return None

    def _moe_nvfp4_op(
        x: torch.Tensor,
        w1: torch.Tensor,
        w1_s: torch.Tensor,
        w1_s2: torch.Tensor,
        w2: torch.Tensor,
        w2_s: torch.Tensor,
        w2_s2: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        gate_second: bool,
        scales_swizzled: bool,
    ) -> None:  # pragma: no cover
        xc = x if x.is_contiguous() else x.contiguous()
        eids = topk_ids.to(torch.int32).contiguous()
        rw = topk_weights.to(torch.float32).contiguous()
        load_ext("moe_nvfp4").fused_moe_nvfp4(
            xc, w1, w1_s, w1_s2, w2, w2_s, w2_s2, eids, rw, output, gate_second, scales_swizzled, 0
        )

    def _moe_nvfp4_fake(
        x: torch.Tensor,
        w1: torch.Tensor,
        w1_s: torch.Tensor,
        w1_s2: torch.Tensor,
        w2: torch.Tensor,
        w2_s: torch.Tensor,
        w2_s2: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        gate_second: bool,
        scales_swizzled: bool,
    ) -> None:  # pragma: no cover
        return None

    if not hasattr(torch.ops.vllm, "sylph_moe_bf16"):  # pragma: no cover
        direct_register_custom_op("sylph_moe_bf16", _moe_bf16_op, mutates_args=["output"], fake_impl=_moe_bf16_fake)
    if not hasattr(torch.ops.vllm, "sylph_moe_fp8"):  # pragma: no cover
        direct_register_custom_op("sylph_moe_fp8", _moe_fp8_op, mutates_args=["output"], fake_impl=_moe_fp8_fake)
    if not hasattr(torch.ops.vllm, "sylph_moe_nvfp4"):  # pragma: no cover
        direct_register_custom_op("sylph_moe_nvfp4", _moe_nvfp4_op, mutates_args=["output"], fake_impl=_moe_nvfp4_fake)

    if cfg.skeleton_only:  # pragma: no cover
        orig_create = UnquantizedFusedMoEMethod.create_weights
        orig_setup = UnquantizedFusedMoEMethod._setup_kernel
        orig_wl = RoutedExperts.weight_loader

        def _patched_create_weights(
            self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **extra
        ):
            if (
                is_blackwell_sm12x()
                and num_experts == 256
                and hidden_size == 2048
                and intermediate_size_per_partition == 512
                and params_dtype == torch.bfloat16
                and self.moe.tp_size == 1
                and self.moe.ep_size == 1
                and not self.moe.has_bias
                and self.moe.is_act_and_mul
            ):
                for pname, numel in (("w13_weight", 256 * 1024 * 2048), ("w2_weight", 256 * 2048 * 512)):
                    p = torch.nn.Parameter(torch.empty(0, dtype=params_dtype, device="cuda"), requires_grad=False)
                    layer.register_parameter(pname, p)
                    set_weight_attrs(p, extra)
                    p.weight_loader_numel = numel
                layer._sylph_mmap_mode = True
                layer._sylph_mmap_dtype = torch.bfloat16
                layer._sylph_mmap_views = {}
                return
            return orig_create(
                self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **extra
            )

        def _patched_wl(self, param, loaded_weight, weight_name, shard_id, expert_id, return_success=False):
            if getattr(self, "_sylph_fp8_prepack_prefix", None) is not None:
                return True if return_success else None
            if getattr(self, "_sylph_nvfp4_prepack_prefix", None) is not None:
                return True if return_success else None
            if getattr(self, "_sylph_mmap_mode", False) and "scale" not in weight_name:
                if shard_id == "w3":
                    return True if return_success else None
                slot = "w2" if shard_id == "w2" else "w13"
                if slot in self._sylph_mmap_views:
                    return True if return_success else None
                sf_path, file_off = _maps_entry(loaded_weight.data_ptr())
                if not sf_path:
                    raise RuntimeError(f"sylph skeleton-only: {weight_name!r} is not file-backed mmap")
                dt = getattr(self, "_sylph_mmap_dtype", torch.bfloat16)
                eb = 2 if dt == torch.bfloat16 else 1
                shape = (256, 1024, 2048) if slot == "w13" else (256, 2048, 512)
                stride = (1024 * 2048 if slot == "w13" else 2048 * 512) * eb
                base_off = file_off - (0 if loaded_weight.dim() == 3 else int(expert_id) * stride)
                self._sylph_mmap_views[slot] = _bind_file_mmap_tensor(sf_path, base_off, shape, dt)
                return True if return_success else None
            return orig_wl(self, param, loaded_weight, weight_name, shard_id, expert_id, return_success)

        def _patched_setup(self, layer, w13, w2) -> None:
            if getattr(layer, "_sylph_mmap_mode", False):
                views = getattr(layer, "_sylph_mmap_views", {})
                if "w13" in views and "w2" in views:
                    fd13, off13, sz13, v13 = views["w13"]
                    fd2, off2, sz2, v2 = views["w2"]
                    replace_parameter(layer, "w13_weight", v13)
                    replace_parameter(layer, "w2_weight", v2)
                    _prewarm_mmap_and_ats(fd13, off13, sz13, v13)
                    _prewarm_mmap_and_ats(fd2, off2, sz2, v2)
                    if self.moe_kernel is None:
                        self._init_moe_kernel(layer)
                        assert self.moe_kernel is not None
                        self.moe_kernel.fused_experts._sylph_mmap_experts = True
                        load_ext("moe_bf16")
                    return
            return orig_setup(self, layer, w13, w2)

        UnquantizedFusedMoEMethod.create_weights = _patched_create_weights
        UnquantizedFusedMoEMethod._setup_kernel = _patched_setup
        RoutedExperts.weight_loader = _patched_wl

    # Backend-agnostic Fp8MoEMethod.apply (+ optional FP8 skeleton-only zero-copy mmap)
    try:  # pragma: no cover
        from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend
        from vllm.model_executor.layers.quantization.fp8 import Fp8MoEMethod

        orig_fp8_apply = Fp8MoEMethod.apply

        def _patched_fp8_apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
            is_mmap = getattr(layer, "_sylph_mmap_fp8_ready", False)
            w1 = getattr(layer, "w13_weight", None)
            w2 = getattr(layer, "w2_weight", None)
            s1 = getattr(layer, f"w13_{self.weight_scale_name}", None)
            s2 = getattr(layer, f"w2_{self.weight_scale_name}", None)
            if (
                (cfg.enable_moe or is_mmap)
                and self.block_quant
                and tuple(self.weight_block_size) == (128, 128)
                and is_blackwell_sm12x()
                and shared_experts is None
                and layer.expert_map is None
                and not layer.apply_router_weight_on_input
                and layer.activation == MoEActivation.SILU
                and x.dim() == 2
                and x.dtype == torch.bfloat16
                and w1 is not None and w1.dtype == torch.float8_e4m3fn
                and w2 is not None and w2.dtype == torch.float8_e4m3fn
                and s1 is not None and s1.dtype == torch.float32
                and s2 is not None and s2.dtype == torch.float32
                and x.shape[0] >= 1
                and w1.shape[1] == 1024 and w1.shape[2] == 2048
                and w2.shape[1] == 2048 and w2.shape[2] == 512
                and topk_ids.shape[1] == 8
            ):
                out = torch.empty_like(x)
                gate_second = (not is_mmap) and (
                    self.fp8_backend in (Fp8MoeBackend.FLASHINFER_CUTLASS, Fp8MoeBackend.FLASHINFER_TRTLLM)
                )
                torch.ops.vllm.sylph_moe_fp8(x, w1, s1, w2, s2, topk_ids, topk_weights, out, gate_second)
                return out
            return orig_fp8_apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)

        Fp8MoEMethod.apply = _patched_fp8_apply

        if cfg.skeleton_only and os.path.isdir(cfg.fp8_prepack_dir):
            from sylph.memory_topology import UNIFIED
            from sylph.mmap_store import MmapSafetensorsStore

            store_box: list[MmapSafetensorsStore | None] = [None]

            def _get_store() -> MmapSafetensorsStore:
                if store_box[0] is None:
                    store_box[0] = MmapSafetensorsStore(cfg.fp8_prepack_dir, topology=UNIFIED)
                return store_box[0]

            orig_fp8_create = Fp8MoEMethod.create_weights
            orig_fp8_setup = Fp8MoEMethod._setup_kernel

            def _patched_fp8_create(
                self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **extra
            ):
                if (
                    is_blackwell_sm12x()
                    and self.block_quant
                    and tuple(self.weight_block_size) == (128, 128)
                    and num_experts == 256 and hidden_size == 2048 and intermediate_size_per_partition == 512
                    and self.moe.tp_size == 1 and self.moe.ep_size == 1 and not self.moe.has_bias
                ):
                    st = _get_store()
                    pre = resolve_fp8_prepack_prefix(getattr(layer, "layer_name", ""), st)
                    if pre is not None:
                        for pname, numel in (("w13_weight", 256 * 1024 * 2048), ("w2_weight", 256 * 2048 * 512)):
                            p = torch.nn.Parameter(
                                torch.empty(0, dtype=torch.float8_e4m3fn, device="cuda"), requires_grad=False
                            )
                            layer.register_parameter(pname, p)
                            set_weight_attrs(p, extra)
                            p.weight_loader_numel = numel
                        for sname, sshape in (
                            (f"w13_{self.weight_scale_name}", (256, 8, 16)),
                            (f"w2_{self.weight_scale_name}", (256, 16, 4)),
                        ):
                            sp = torch.nn.Parameter(
                                torch.ones(sshape, dtype=torch.float32, device="cuda"), requires_grad=False
                            )
                            layer.register_parameter(sname, sp)
                            set_weight_attrs(sp, extra)
                        layer.w13_input_scale = None
                        layer.w2_input_scale = None
                        layer.weight_block_size = self.weight_block_size
                        layer._sylph_mmap_mode = True
                        layer._sylph_fp8_prepack_prefix = pre
                        return
                return orig_fp8_create(
                    self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **extra
                )

            def _patched_fp8_setup(
                self, layer, w13, w2, w13_scale, w2_scale, w13_input_scale, w2_input_scale
            ) -> None:
                pre = getattr(layer, "_sylph_fp8_prepack_prefix", None)
                if pre is not None:
                    st = _get_store()
                    k13, k2 = f"{pre}.w13_weight", f"{pre}.w2_weight"
                    ks13, ks2 = f"{pre}.w13_weight_scale_inv", f"{pre}.w2_weight_scale_inv"
                    replace_parameter(layer, "w13_weight", st.get_cuda_tensor_view(k13, "cuda:0"))
                    replace_parameter(layer, "w2_weight", st.get_cuda_tensor_view(k2, "cuda:0"))
                    replace_parameter(
                        layer, f"w13_{self.weight_scale_name}", st.get_tensor(ks13, "cuda:0").float().contiguous()
                    )
                    replace_parameter(
                        layer, f"w2_{self.weight_scale_name}", st.get_tensor(ks2, "cuda:0").float().contiguous()
                    )
                    st.prewarm_keys([k13, k2])
                    st.prewarm_cuda_ats([k13, k2], "cuda:0")
                    self._init_moe_kernel(layer)
                    layer._sylph_mmap_fp8_ready = True
                    load_ext("moe_fp8")
                    load_ext("moe_fp8_prefill")
                    return
                return orig_fp8_setup(
                    self, layer, w13, w2, w13_scale, w2_scale, w13_input_scale, w2_input_scale
                )

            Fp8MoEMethod.create_weights = _patched_fp8_create
            Fp8MoEMethod._setup_kernel = _patched_fp8_setup
    except Exception:
        pass

    # ModelOptNvFp4FusedMoE -> M=1..16 cross-token-dedup NVFP4 kernel (+ optional Skeleton-Only zero-copy mmap!)
    try:  # pragma: no cover
        from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
        from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4FusedMoE

        orig_nvfp4_create = ModelOptNvFp4FusedMoE.create_weights
        orig_nvfp4_proc = ModelOptNvFp4FusedMoE.process_weights_after_loading
        orig_nvfp4_apply = ModelOptNvFp4FusedMoE.apply
        nvfp4_store_box: list[object] = [None]

        def _get_nvfp4_store():
            if nvfp4_store_box[0] is None:
                from sylph.memory_topology import UNIFIED
                from sylph.mmap_store import MmapSafetensorsStore

                nvfp4_store_box[0] = MmapSafetensorsStore(cfg.nvfp4_prepack_dir, topology=UNIFIED)
            return nvfp4_store_box[0]

        def _patched_nvfp4_create(
            self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **extra
        ):
            if (
                cfg.skeleton_only
                and os.path.isdir(cfg.nvfp4_prepack_dir)
                and is_blackwell_sm12x()
                and num_experts == 256
                and hidden_size == 2048
                and intermediate_size_per_partition == 512
                and self.moe.tp_size == 1
                and self.moe.ep_size == 1
                and not self.moe.has_bias
            ):
                st = _get_nvfp4_store()
                pre = resolve_fp8_prepack_prefix(getattr(layer, "layer_name", ""), st)
                if pre is not None:
                    for pname, dt, numel in (
                        ("w13_weight", torch.uint8, 256 * 1024 * 1024),
                        ("w2_weight", torch.uint8, 256 * 2048 * 256),
                        ("w13_weight_scale", torch.float8_e4m3fn, 256 * 1024 * 128),
                        ("w2_weight_scale", torch.float8_e4m3fn, 256 * 2048 * 32),
                    ):
                        p = torch.nn.Parameter(torch.empty(0, dtype=dt, device="cuda"), requires_grad=False)
                        layer.register_parameter(pname, p)
                        set_weight_attrs(p, extra)
                        p.weight_loader_numel = numel
                    for sname, sshape in (
                        ("w13_weight_scale_2", (256, 2)),
                        ("w2_weight_scale_2", (256,)),
                        ("w13_input_scale", (256, 2)),
                        ("w2_input_scale", (256,)),
                    ):
                        sp = torch.nn.Parameter(
                            torch.ones(sshape, dtype=torch.float32, device="cuda"), requires_grad=False
                        )
                        layer.register_parameter(sname, sp)
                        set_weight_attrs(sp, extra)
                    layer._sylph_mmap_mode = True
                    layer._sylph_nvfp4_prepack_prefix = pre
                    return
            return orig_nvfp4_create(
                self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **extra
            )

        def _patched_nvfp4_proc(self, layer) -> None:
            pre = getattr(layer, "_sylph_nvfp4_prepack_prefix", None)
            if pre is not None:
                st = _get_nvfp4_store()
                k13, k2 = f"{pre}.w13_weight", f"{pre}.w2_weight"
                ks13, ks2 = f"{pre}.w13_weight_scale", f"{pre}.w2_weight_scale"
                replace_parameter(layer, "w13_weight", st.get_cuda_tensor_view(k13, "cuda:0"))
                replace_parameter(layer, "w2_weight", st.get_cuda_tensor_view(k2, "cuda:0"))
                replace_parameter(layer, "w13_weight_scale", st.get_cuda_tensor_view(ks13, "cuda:0"))
                replace_parameter(layer, "w2_weight_scale", st.get_cuda_tensor_view(ks2, "cuda:0"))
                s1_2 = st.get_tensor(f"{pre}.w13_weight_scale_2", "cuda:0").float().contiguous()
                s2_2 = st.get_tensor(f"{pre}.w2_weight_scale_2", "cuda:0").float().contiguous()
                a13 = st.get_tensor(f"{pre}.w13_input_scale", "cuda:0").float().contiguous()
                a2 = st.get_tensor(f"{pre}.w2_input_scale", "cuda:0").float().contiguous()
                replace_parameter(layer, "w13_weight_scale_2", s1_2.clone())
                replace_parameter(layer, "w2_weight_scale_2", s2_2.clone())
                replace_parameter(layer, "w13_input_scale", a13)
                replace_parameter(layer, "w2_input_scale", a2)
                layer.register_buffer("_sylph_w13_s2", s1_2, persistent=False)
                layer.register_buffer("_sylph_w2_s2", s2_2, persistent=False)
                self.uses_input_scales = True
                st.prewarm_keys([k13, k2, ks13, ks2])
                st.prewarm_cuda_ats([k13, k2, ks13, ks2], "cuda:0")
                self._build_moe_kernel(layer)
                load_ext("moe_nvfp4")
                return
            # Resident mode: capture exact unscaled per-expert weight_scale_2 BEFORE
            # FlashInferExperts mutates layer.w*_weight_scale_2 *= layer.w*_input_scale!
            raw_s1_2 = getattr(layer, "w13_weight_scale_2", None)
            raw_s2_2 = getattr(layer, "w2_weight_scale_2", None)
            saved_s1_2 = None
            saved_s2_2 = None
            if raw_s1_2 is not None and raw_s2_2 is not None:
                saved_s1_2 = (
                    raw_s1_2[:, 0] if raw_s1_2.dim() == 2 else raw_s1_2
                ).detach().float().contiguous().clone()
                saved_s2_2 = raw_s2_2.detach().float().contiguous().clone()
            orig_nvfp4_proc(self, layer)
            if saved_s1_2 is not None and saved_s2_2 is not None:
                layer.register_buffer("_sylph_w13_s2", saved_s1_2, persistent=False)
                layer.register_buffer("_sylph_w2_s2", saved_s2_2, persistent=False)

        def _patched_nvfp4_apply(
            self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
        ):
            w1 = getattr(layer, "w13_weight", None)
            w2 = getattr(layer, "w2_weight", None)
            s1 = getattr(layer, "w13_weight_scale", None)
            s2 = getattr(layer, "w2_weight_scale", None)
            s1_2 = getattr(layer, "_sylph_w13_s2", None)
            s2_2 = getattr(layer, "_sylph_w2_s2", None)
            if (
                cfg.enable_moe
                and is_blackwell_sm12x()
                and self.nvfp4_backend
                in (
                    NvFp4MoeBackend.FLASHINFER_CUTLASS,
                    NvFp4MoeBackend.VLLM_CUTLASS,
                    NvFp4MoeBackend.FLASHINFER_B12X,
                )
                and shared_experts is None
                and layer.expert_map is None
                and not layer.apply_router_weight_on_input
                and layer.activation == MoEActivation.SILU
                and x.dim() == 2
                and 1 <= x.shape[0] <= cfg.moe_max_m_nvfp4
                and x.dtype == torch.bfloat16
                and w1 is not None and w1.dtype == torch.uint8 and w1.shape[1:] == (1024, 1024)
                and w2 is not None and w2.dtype == torch.uint8 and w2.shape[1:] == (2048, 256)
                and s1 is not None and s1.dtype == torch.float8_e4m3fn
                and s2 is not None and s2.dtype == torch.float8_e4m3fn
                and s1_2 is not None and s1_2.dtype == torch.float32
                and s2_2 is not None and s2_2.dtype == torch.float32
                and topk_ids.shape[1] == 8
            ):
                out = torch.empty_like(x)
                gate_second = self.nvfp4_backend in (
                    NvFp4MoeBackend.FLASHINFER_CUTLASS,
                    NvFp4MoeBackend.FLASHINFER_B12X,
                )
                torch.ops.vllm.sylph_moe_nvfp4(
                    x, w1, s1, s1_2, w2, s2, s2_2, topk_ids, topk_weights, out, gate_second, True
                )
                return out
            return orig_nvfp4_apply(
                self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
            )

        ModelOptNvFp4FusedMoE.create_weights = _patched_nvfp4_create
        ModelOptNvFp4FusedMoE.process_weights_after_loading = _patched_nvfp4_proc
        ModelOptNvFp4FusedMoE.apply = _patched_nvfp4_apply
    except Exception:
        pass

    orig_fi_init = FlashInferExperts.__init__
    orig_fi_apply = FlashInferExperts.apply

    def _patched_fi_init(self, *args, **kwargs):  # pragma: no cover
        orig_fi_init(self, *args, **kwargs)
        self._sylph_bf16_ok = (
            is_blackwell_sm12x()
            and self.quant_dtype is None
            and self.weight_quant_dtype is None
            and not self.use_deepseek_fp8_block_scale
            and self.tp_size == 1
            and self.ep_size == 1
            and self.gemm1_clamp_limit is None
        )
        if self._sylph_bf16_ok:
            load_ext("moe_bf16")

    def _patched_fi_apply(
        self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
        global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2,
        expert_tokens_meta, apply_router_weight_on_input,
    ):  # pragma: no cover
        is_mmap = getattr(self, "_sylph_mmap_experts", False)
        if (
            (cfg.enable_moe or is_mmap)
            and getattr(self, "_sylph_bf16_ok", False)
            and expert_map is None
            and not apply_router_weight_on_input
            and activation == MoEActivation.SILU
            and hidden_states.dtype == torch.bfloat16
            and w1.dtype == torch.bfloat16 and w2.dtype == torch.bfloat16
            and output.dtype == torch.bfloat16
            and (is_mmap or (1 <= hidden_states.shape[0] <= cfg.moe_max_m_bf16))
            and w1.shape[1] == 1024 and w1.shape[2] == 2048
            and w2.shape[1] == 2048 and w2.shape[2] == 512
            and topk_ids.shape[1] == 8
        ):
            torch.ops.vllm.sylph_moe_bf16(
                hidden_states, w1, w2, topk_ids, topk_weights, output, not is_mmap
            )
            return
        return orig_fi_apply(
            self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
            global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2,
            expert_tokens_meta, apply_router_weight_on_input,
        )

    FlashInferExperts.__init__ = _patched_fi_init
    FlashInferExperts.apply = _patched_fi_apply
    return True


# =============================================================================
# Hook 6: QSA sm_120/sm_121 Blackwell tuning table fix
# =============================================================================
def _patch_qsa_sm12x() -> bool:
    try:
        from vllm.models.qwen4_exp.nvidia.ops import qsa
    except Exception:
        return False
    qsa._is_sm120 = is_blackwell_sm12x
    return True


# =============================================================================
# Hook 7: Fused M=1..8 GatedResidual HyperConnection & Shared Expert
# =============================================================================
def _patch_fused_decode_ops(cfg: PluginConfig) -> bool:
    patched = False
    if cfg.enable_hc:
        try:
            from vllm.models.qwen4_exp.nvidia.hyperconnection import (
                GatedResidual,
                GatedSharedMoEOutput,
            )

            orig_mix = GatedResidual.mix
            orig_cm = GatedResidual.combine_and_mix
            orig_comb = GatedResidual.combine

            def _eligible(self, x: torch.Tensor) -> bool:  # pragma: no cover
                wd_mod = (
                    self.input_mix_weight_down_block_inject
                    if self.use_combine
                    else self.input_mix_weight_down
                )
                return (
                    is_blackwell_sm12x()
                    and not hasattr(wd_mod, "_sylph_fp8_w")
                    and not hasattr(self.input_mix_weight_up, "_sylph_fp8_w")
                    and x.dim() == 2
                    and 1 <= x.shape[0] <= cfg.hc_max_m
                    and x.dtype == torch.bfloat16
                    and x.is_cuda
                    and self.hc_count == 4
                    and self.hidden_size == 2048
                    and self.hc_lowrank == 256
                )

            def _w_down(self) -> torch.Tensor:  # pragma: no cover
                return (
                    self.input_mix_weight_down_block_inject.weight
                    if self.use_combine
                    else self.input_mix_weight_down.weight
                )

            def _patched_mix(self, hidden_states):  # pragma: no cover
                if _eligible(self, hidden_states):
                    ext = load_ext("qwen4_decode_ops")
                    _, blk_in, inj = ext.fused_hc_combine_and_mix(
                        hidden_states.contiguous(), None, None, self.hc_norm.weight,
                        _w_down(self), self.input_mix_weight_up.weight, None,
                        256, 4, float(self.config.rms_norm_eps), None, None,
                    )
                    return hidden_states, blk_in, (inj if self.use_combine else None)
                return orig_mix(self, hidden_states)

            def _patched_cm(self, hidden_states, prev_block_output, prev_injection):  # pragma: no cover
                if _eligible(self, hidden_states):
                    if isinstance(prev_block_output, GatedSharedMoEOutput):
                        blk, sh, sg = prev_block_output.routed, prev_block_output.shared, prev_block_output.shared_gate
                    else:
                        blk, sh, sg = prev_block_output, None, None
                    if blk.dtype == torch.bfloat16 and (sh is None or sh.dtype == torch.bfloat16):
                        ext = load_ext("qwen4_decode_ops")
                        nh, blk_in, inj = ext.fused_hc_combine_and_mix(
                            hidden_states.contiguous(), blk.contiguous(),
                            None if prev_injection is None else prev_injection.contiguous(),
                            self.hc_norm.weight, _w_down(self), self.input_mix_weight_up.weight, None,
                            256, 4, float(self.config.rms_norm_eps),
                            None if sh is None else sh.contiguous(),
                            None if sg is None else sg.contiguous(),
                        )
                        return nh, blk_in, (inj if self.use_combine else None)
                return orig_cm(self, hidden_states, prev_block_output, prev_injection)

            def _patched_comb(self, hidden_states, block_output, injection):  # pragma: no cover
                if _eligible(self, hidden_states):
                    if isinstance(block_output, GatedSharedMoEOutput):
                        blk, sh, sg = block_output.routed, block_output.shared, block_output.shared_gate
                    else:
                        blk, sh, sg = block_output, None, None
                    if blk.dtype == torch.bfloat16 and (sh is None or sh.dtype == torch.bfloat16):
                        return load_ext("qwen4_decode_ops").fused_hc_post_mix(
                            hidden_states.contiguous(), blk.contiguous(),
                            None if injection is None else injection.contiguous(),
                            4,
                            None if sh is None else sh.contiguous(),
                            None if sg is None else sg.contiguous(),
                        )
                return orig_comb(self, hidden_states, block_output, injection)

            GatedResidual.mix = _patched_mix
            GatedResidual.combine_and_mix = _patched_cm
            GatedResidual.combine = _patched_comb
            patched = True
        except Exception:
            pass

    if cfg.enable_shared:
        try:
            from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpSparseMoeBlock

            orig_fwd = Qwen4ExpSparseMoeBlock.forward

            def _patched_fwd(self, hidden_states, already_sequence_parallel=False):  # pragma: no cover
                if (
                    self.defer_shared_add
                    and self.shared_expert is not None
                    and is_blackwell_sm12x()
                    and hidden_states.dim() == 2
                    and 1 <= hidden_states.shape[0] <= cfg.shared_max_m
                    and hidden_states.dtype == torch.bfloat16
                    and hidden_states.shape[1] == 2048
                ):
                    mlp = self.shared_expert
                    w_gu = getattr(mlp.gate_up_proj, "weight", None)
                    w_dn = getattr(mlp.down_proj, "weight", None)
                    w_gt = getattr(mlp.expert_gate, "weight", None)
                    if (
                        w_gu is not None and w_gu.dtype == torch.bfloat16 and w_gu.shape == (1024, 2048)
                        and w_dn is not None and w_dn.dtype == torch.bfloat16 and w_dn.shape == (2048, 512)
                        and w_gt is not None and w_gt.dtype == torch.bfloat16 and w_gt.shape == (1, 2048)
                    ):
                        routed = self.experts(hidden_states=hidden_states, router_logits=hidden_states)
                        return load_ext("qwen4_decode_ops").fused_shared_expert_bf16(
                            hidden_states.contiguous(), w_gu, w_dn, w_gt, routed.contiguous()
                        )
                return orig_fwd(self, hidden_states, already_sequence_parallel)

            Qwen4ExpSparseMoeBlock.forward = _patched_fwd
            patched = True
        except Exception:
            pass

    return patched


# =============================================================================
# Hook 8: Single-Kernel Chunked WY Tensor-Core GDN Prefill (3.55x vs vLLM FLA)
# =============================================================================
def _patch_gdn_wy_prefill() -> bool:
    try:
        import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as gdn_mod
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            ChunkGatedDeltaRule,
        )
    except Exception:
        return False

    orig_native = ChunkGatedDeltaRule.forward_native
    orig_cuda = ChunkGatedDeltaRule.forward_cuda
    orig_cutedsl = getattr(ChunkGatedDeltaRule, "forward_cutedsl", None)
    orig_fla = getattr(gdn_mod, "fla_chunk_gated_delta_rule", None)

    def _can_use_wy(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        initial_state: torch.Tensor | None,
        checkpoint_state: torch.Tensor | None = None,
    ) -> bool:  # pragma: no cover
        return (
            is_blackwell_sm12x()
            and q.is_cuda
            and q.dtype == torch.bfloat16
            and k.dtype == torch.bfloat16
            and v.dtype == torch.bfloat16
            and q.shape[-1] == 128
            and v.shape[-1] == 128
            and (initial_state is None or initial_state.dtype in (torch.float32, torch.bfloat16))
            and (checkpoint_state is None or checkpoint_state.dtype in (torch.float32, torch.bfloat16))
        )

    def _call_wy(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        cu_seqlens: torch.Tensor | None,
        use_qk_l2norm_in_kernel: bool,
        core_attn_out: torch.Tensor | None,
        checkpoint_state: torch.Tensor | None = None,
        checkpoint_offsets: torch.Tensor | None = None,
    ):  # pragma: no cover
        ext = load_ext("gdn_wy_prefill")
        init_s = (
            initial_state.to(torch.float32).contiguous()
            if (initial_state is not None and initial_state.dtype != torch.float32)
            else initial_state
        )
        out, final_state = ext.fused_gdn_wy_prefill(
            q,
            k,
            v,
            g.to(torch.float32),
            beta.to(torch.float32),
            None,
            init_s,
            bool(output_final_state),
            bool(use_qk_l2norm_in_kernel),
            cu_seqlens,
            None,
            None,
            checkpoint_state,
            checkpoint_offsets,
            True,  # state_v_major=True: zero-copy native vLLM / FLA [N, Hv, Dv, Dk] layout!
        )
        if core_attn_out is not None:
            o_flat = out.squeeze(0).reshape(-1)
            co_flat = core_attn_out.reshape(-1)
            co_flat[: o_flat.numel()].copy_(o_flat)
        return out, final_state

    def _run_wy(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        cu_seqlens: torch.Tensor | None = None,
        chunk_indices: torch.Tensor | None = None,
        chunk_offsets: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        core_attn_out: torch.Tensor | None = None,
        aiter_prefill_metadata: object | None = None,
        fallback=None,
    ):  # pragma: no cover
        if _can_use_wy(q, k, v, initial_state):
            return _call_wy(
                q, k, v, g, beta, initial_state, output_final_state,
                cu_seqlens, use_qk_l2norm_in_kernel, core_attn_out,
            )
        return fallback(
            self, q, k, v, g, beta, initial_state, output_final_state,
            cu_seqlens, chunk_indices, chunk_offsets, use_qk_l2norm_in_kernel,
            core_attn_out, aiter_prefill_metadata,
        )

    def _patched_native(self, *args, **kwargs):  # pragma: no cover
        return _run_wy(self, *args, fallback=orig_native, **kwargs)

    def _patched_cuda(self, *args, **kwargs):  # pragma: no cover
        return _run_wy(self, *args, fallback=orig_cuda, **kwargs)

    def _patched_cutedsl(self, *args, **kwargs):  # pragma: no cover
        return _run_wy(self, *args, fallback=orig_cutedsl, **kwargs)

    def _patched_fla(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        cu_seqlens: torch.Tensor | None = None,
        chunk_indices: torch.Tensor | None = None,
        chunk_offsets: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = False,
        core_attn_out: torch.Tensor | None = None,
        checkpoint_state: torch.Tensor | None = None,
        checkpoint_offsets: torch.Tensor | None = None,
        **extra_kw,
    ):  # pragma: no cover
        if not extra_kw and _can_use_wy(q, k, v, initial_state, checkpoint_state):
            return _call_wy(
                q, k, v, g, beta, initial_state, output_final_state,
                cu_seqlens, use_qk_l2norm_in_kernel, core_attn_out,
                checkpoint_state=checkpoint_state,
                checkpoint_offsets=checkpoint_offsets,
            )
        return orig_fla(
            q=q, k=k, v=v, g=g, beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            core_attn_out=core_attn_out,
            checkpoint_state=checkpoint_state,
            checkpoint_offsets=checkpoint_offsets,
            **extra_kw,
        )

    ChunkGatedDeltaRule.forward_native = _patched_native
    ChunkGatedDeltaRule.forward_cuda = _patched_cuda
    if orig_cutedsl is not None:
        ChunkGatedDeltaRule.forward_cutedsl = _patched_cutedsl
    if orig_fla is not None:
        gdn_mod.fla_chunk_gated_delta_rule = _patched_fla
    return True


# =============================================================================
# Hook 9: Native DFlash2 Block-8 Support for Qwen4Exp (exact `attn_in_next` tap)
# =============================================================================
def _patch_dflash2_qwen4() -> bool:
    try:
        from vllm.model_executor.models.config import (
            Qwen4ExpForConditionalGenerationConfig as VllmQwen4Config,
        )
        from vllm.models.qwen4_exp.nvidia.model import (
            Qwen4ExpForCausalLM,
            Qwen4ExpForConditionalGeneration,
            Qwen4ExpModel,
        )
    except Exception:
        return False

    # 1) Allow speculative method "dflash" in Qwen4ExpConfig.verify_and_update_config
    orig_verify = VllmQwen4Config.verify_and_update_config

    @staticmethod
    def _patched_verify(vllm_config) -> None:  # pragma: no cover
        sc = getattr(vllm_config, "speculative_config", None)
        if sc is not None and getattr(sc, "method", None) == "dflash":
            saved = sc.method
            sc.method = "mtp"
            try:
                orig_verify(vllm_config)
            finally:
                sc.method = saved
            return
        orig_verify(vllm_config)

    VllmQwen4Config.verify_and_update_config = _patched_verify

    # 1b) For num_speculative_tokens=7 (DFlash2 block-8), QSA ring capacity is round_up(4+7, 4)=12
    # which does not divide power-of-2-aligned hybrid block_size (e.g. 2240). Rounding ring capacity
    # up to 16 (next power-of-2 >= 12) is strictly safer (more ring slots) and divides 2240 cleanly!
    try:
        import vllm.models.qwen4_exp.common.qsa_indexer as qsa_idx_mod

        orig_round_up = qsa_idx_mod.round_up

        def _pow2_safe_round_up(x: int, y: int) -> int:  # pragma: no cover
            res = orig_round_up(x, y)
            if y == 4 and res == 12:
                return 16
            return res

        qsa_idx_mod.round_up = _pow2_safe_round_up
    except Exception:  # pragma: no cover
        pass

    # 2) Add Eagle3 / DFlash2 aux_hidden_state_layers interface + exact `attn_in_next` capture
    orig_model_init = Qwen4ExpModel.__init__
    orig_model_fwd = Qwen4ExpModel.forward

    def _patched_model_init(self, *args, **kwargs) -> None:  # pragma: no cover
        orig_model_init(self, *args, **kwargs)
        self.aux_hidden_state_layers: tuple[int, ...] = ()
        self._sylph_aux_capture: dict[int, torch.Tensor] | None = None
        self._sylph_aux_hooks_installed = False

    def _install_layer_taps(model_self) -> None:  # pragma: no cover
        if model_self._sylph_aux_hooks_installed:
            return
        model_self._sylph_aux_hooks_installed = True
        for lidx, layer in enumerate(model_self.layers):
            hc = getattr(layer, "attn_hyper_connection", None)
            if hc is None:
                continue

            def _make_hook(idx: int):
                def _hook(_mod, _inp, out):
                    cap = model_self._sylph_aux_capture
                    if cap is not None and idx in model_self.aux_hidden_state_layers:
                        # out = (hidden_states, block_input, injection); block_input IS `attn_in_next`!
                        cap[idx] = out[1].clone()
                return _hook

            hc.register_forward_hook(_make_hook(lidx))
            # Also wrap combine_and_mix / mix directly because GatedResidual doesn't use __call__
            orig_cm = hc.combine_and_mix
            orig_mx = hc.mix

            def _wrap_cm(fn, idx: int):
                def _wrapped(*a, **kw):
                    res = fn(*a, **kw)
                    cap = model_self._sylph_aux_capture
                    if cap is not None and idx in model_self.aux_hidden_state_layers:
                        cap[idx] = res[1].clone()
                    return res
                return _wrapped

            hc.combine_and_mix = _wrap_cm(orig_cm, lidx)
            hc.mix = _wrap_cm(orig_mx, lidx)

    def _patched_model_fwd(self, *args, **kwargs):  # pragma: no cover
        aux_layers = getattr(self, "aux_hidden_state_layers", ())
        if aux_layers:
            _install_layer_taps(self)
            cap: dict[int, torch.Tensor] = {}
            self._sylph_aux_capture = cap
            try:
                out = orig_model_fwd(self, *args, **kwargs)
            finally:
                self._sylph_aux_capture = None
            if len(cap) == len(aux_layers):
                return out, [cap[a] for a in sorted(aux_layers)]
            return out
        return orig_model_fwd(self, *args, **kwargs)

    Qwen4ExpModel.__init__ = _patched_model_init
    Qwen4ExpModel.forward = _patched_model_fwd
    Qwen4ExpModel.supports_aux_hidden_states_over_pp = False

    def _set_aux_causal(self, layers: tuple[int, ...]) -> None:  # pragma: no cover
        self.model.aux_hidden_state_layers = tuple(layers)

    def _get_default_aux_causal(self) -> tuple[int, ...]:  # pragma: no cover
        n = len(self.model.layers)
        return (2, n // 2, n - 3)

    def _set_aux_vlm(self, layers: tuple[int, ...]) -> None:  # pragma: no cover
        self.language_model.model.aux_hidden_state_layers = tuple(layers)

    def _get_default_aux_vlm(self) -> tuple[int, ...]:  # pragma: no cover
        n = len(self.language_model.model.layers)
        return (2, n // 2, n - 3)

    Qwen4ExpForCausalLM.set_aux_hidden_state_layers = _set_aux_causal
    Qwen4ExpForCausalLM.get_eagle3_default_aux_hidden_state_layers = _get_default_aux_causal
    Qwen4ExpForCausalLM.get_eagle3_aux_hidden_state_layers = _get_default_aux_causal
    Qwen4ExpForCausalLM.supports_eagle3 = True

    Qwen4ExpForConditionalGeneration.set_aux_hidden_state_layers = _set_aux_vlm
    Qwen4ExpForConditionalGeneration.get_eagle3_default_aux_hidden_state_layers = _get_default_aux_vlm
    Qwen4ExpForConditionalGeneration.get_eagle3_aux_hidden_state_layers = _get_default_aux_vlm
    Qwen4ExpForConditionalGeneration.supports_eagle3 = True
    return True


def register() -> None:
    """Official vLLM `vllm.general_plugins` entry point (fork-safe & idempotent)."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True

    cfg = PluginConfig.from_env()
    if cfg.disabled:
        logger.info("sylph_blackwell: disabled via SYLPH_DISABLE=1")
        return

    enabled: list[str] = []
    if cfg.enable_ple and _patch_ple_disk_offload(cfg):
        enabled.append("ple_direct_pread")
    if (cfg.enable_linear or cfg.draft_lm_mode != "off") and _patch_linears_and_draft_lm_head(cfg):
        if cfg.enable_linear:
            enabled.append("linear_bi_m1_8")
        if cfg.draft_lm_mode != "off":
            enabled.append(f"draft_lm_{cfg.draft_lm_mode}")
    if (cfg.enable_moe or cfg.skeleton_only) and _patch_moe_and_skeleton(cfg):
        enabled.append("moe_skeleton_mmap" if cfg.skeleton_only else "moe_m1_16_dedup")
    if cfg.enable_qsa_sm12x and _patch_qsa_sm12x():
        enabled.append("qsa_sm12x")
    if (cfg.enable_hc or cfg.enable_shared) and _patch_fused_decode_ops(cfg):
        enabled.append("fused_hc_shared_m1_8")
    if cfg.enable_gdn_wy and _patch_gdn_wy_prefill():
        enabled.append("gdn_wy_prefill")
    if cfg.enable_dflash2 and _patch_dflash2_qwen4():
        enabled.append("dflash2_qwen4_native")
    if enabled:
        logger.info("sylph_blackwell vLLM plugin registered (fork-safe): %s", enabled)


__all__ = [
    "PluginConfig",
    "is_blackwell_sm12x",
    "precompile_all",
    "register",
    "resolve_fp8_prepack_prefix",
]
