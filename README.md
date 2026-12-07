<p align="center">
  <img src="assets/sylph-hero.jpg" alt="Sylph — Blackwell CUDA kernel and zero-copy offloading vLLM plugin" width="100%" />
</p>

# Sylph

**Blackwell (`sm_120a` / `sm_121a`) CUDA kernel and zero-copy offloading plugin for vLLM.**

Sylph installs as a standard `vllm.general_plugins` package (`sylph_blackwell`) inside stock [`vllm/vllm-openai:qwen4`](https://hub.docker.com/r/vllm/vllm-openai). It requires no patches to vLLM. Every CUDA kernel compiles with zero register spills (`ptxas -v` on `sm_120a` and `sm_121a`) and is validated internally for numerical accuracy, batch invariance, and CUDA-graph safety.

---

## One-Click Install

Requirements:
- NVIDIA Blackwell GPU (`sm_120` RTX PRO 6000 / RTX 5090, or `sm_121` DGX Spark GB10) with driver `>= 580`
- Docker with the NVIDIA Container Toolkit
- `60–80 GiB` free disk space in `HF_CACHE_DIR` (default: `~/.cache/huggingface`)

Clone and run `./install.sh`:

```bash
git clone https://github.com/eelbaz/sylph.git
cd sylph
./install.sh
```

`./install.sh` verifies Docker, GPU capability, and disk space, pulls `vllm/vllm-openai:qwen4`, downloads the model, prepacks experts on first run, compiles the Blackwell kernels, and waits until `http://127.0.0.1:8003/health` responds.

### Presets (`./install.sh --mode <mode>`)

| Command | Hardware | Model & Weights | Total GPU (`nvidia-smi`) | Host RAM Free | Context (`KV Pool`) | Prose (`thermo`) | Code (`T=0`) | Thinking (`high`) |
|---|---|---|---:|---:|---|---:|---:|---:|
| **`./install.sh --mode lowram`** | DGX Spark GB10 | NVFP4 Skeleton-Only (`8.31 GiB`, text-only, `0 GiB` experts) | **18.5 GiB** | **94 GiB** *(26 GiB used)* | `477K` (`478K`) | **101.7 tok/s** | **145.2 tok/s** | **178.9 tok/s** |
| **`./install.sh`** *(default)* | DGX Spark GB10 | NVFP4 Skeleton-Only (`10.72 GiB`, multimodal, `0 GiB` experts) | 36.2 GiB | **71 GiB** | **1.0M** (`1.64M–1.75M`) | 91.9 tok/s | 131.6 tok/s | 159.9 tok/s |
| **`./install.sh`** *(default)* | RTX PRO 6000 96 GB | NVFP4 Resident + Dense-FP8 + VRAM PLE (`51.9 GiB`) | 82 GiB | 64 GiB | **1.0M** (`1.88M`) | **445.1 tok/s** | **628.0 tok/s** | **737.3 tok/s** |
| `./install.sh --mode resident` | DGX Spark GB10 | NVFP4 Resident + Dense-FP8 (`27.9 GiB`) | 76 GiB | 31 GiB | **1.0M** (`3.29M`) | 93.7 tok/s | 132.6 tok/s | 164.0 tok/s |
| `./install.sh --mode fp8` | DGX Spark GB10 | Official FP8 Skeleton-Only (`8.57 GiB`, untouched BF16 trunk) | 36.6 GiB | 70 GiB | **1.0M** (`1.88M`) | 59.8 tok/s | 80.2 tok/s | 80.8–89.5 tok/s |
| `./install.sh --mode fp8` | RTX PRO 6000 96 GB | Official FP8 Resident (`43.6 GiB`, untouched BF16 trunk) | 82 GiB | 64 GiB | **1.0M** (`2.97M`) | 333.3 tok/s | 453.8 tok/s | 516.6–577.2 tok/s |
| `./install.sh --mode mtp` | RTX PRO 6000 96 GB | Official FP8 + `MTP-3` + NVFP4 KV (`37.3 GiB`) | 82 GiB | 64 GiB | **1.0M** (`5.09M`, `4.85×`) | 284.6 tok/s | 278.7 tok/s | 313.2 tok/s *(3,277 ×64)* |

---

## Lowest-RAM Startup Guide (DGX Spark GB10)

Use `--mode lowram` when you want maximum free RAM (`94 GiB` available out of `121 GiB`) and fastest single-user decode:

```bash
./install.sh --mode lowram
```

What `--mode lowram` sets (all tested live):
- `SYLPH_SKELETON_ONLY=1`: Keeps `0.00 GiB` of routed experts in GPU `cudaMalloc`; streams NVFP4 experts (`17.3 GiB`) from Linux page cache.
- `VLLM_EXTRA_ARGS="--language-model-only --max-num-seqs 16"`: Omits the vision tower (`-0.84 GiB`) and lowers Mamba/GDN state slots from `256` to `16`. This reduces CUDA graphs to `0.51 GiB` (captured in `2 s`) and drops step time from `34.8 ms` to **`31.2 ms`**.
- `VLLM_GPU_MEM_UTIL=0.18` + `VLLM_MAX_BATCHED_TOKENS=2048`: Limits total GPU memory to **`18.5 GiB`** while keeping **`477,120`** tokens of context (`10.72 GiB` KV cache).

Measured live on DGX Spark GB10 (`--mode lowram`):
- **Weights / Graphs / Total GPU:** `8.31 GiB` (`6.15 s` load) / `0.51 GiB` (`2 s` capture) / **`18.51 GiB`** (`18,959 MiB`)
- **System RAM (`free -h`):** `26 GiB` used, **`94 GiB` available** (`48 GiB` free + `47 GiB` reclaimable page cache)
- **Decode (`×1`):** `75.3 tok/s` prose (`steam`), **`101.7 tok/s`** prose (`thermo`), **`145.2 tok/s`** code, **`178.9 tok/s`** thinking (`TTFT 80–88 ms`)
- **Prefill (fresh):** `4,455 tok/s` (`2K`), `5,233 tok/s` (`8K`), **`5,591 tok/s`** (`34K`)

For the lowest lossless FP8 footprint (`6.41 GiB` GPU weights, untouched BF16 trunk, full `1.04M` context, `86 GiB` RAM available):

```bash
VLLM_MODEL=Qwen/Qwen4-35B-A3B-FP8 SYLPH_SPEC_METHOD=mtp SYLPH_DENSE_FP8=0 VLLM_GPU_MEM_UTIL=0.25 ./install.sh --mode fp8
```

*(Measured live: `6.41 GiB` weights, `1,040,019` KV tokens, `86 GiB` RAM free, `52.0 tok/s` prose, `56.6 tok/s` code, `61.1 tok/s` thinking.)*

---

## Verified Benchmarks (`Qwen4-35B-A3B`)

### NVIDIA RTX PRO 6000 Blackwell (`sm_120a`, 96 GiB GDDR7, 188 SMs)

| Configuration | GPU Weights | KV Pool (`1M` Conc.) | Step | TTFT (Short) | Prose (`thermo`) | Code (`T=0`) | Thinking (`high`) | Prefill (`34K`) | Batch (`×16` / `×64`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Stock vLLM FP8 (`MTP-3`) | 37.5 GiB | 2.96M (`2.82×`) | — | 57 ms | 191.3 tok/s | 213.5 tok/s | 188.9 tok/s | — | — |
| Sylph FP8 + `MTP-3` | 37.3 GiB | 5.09M (`4.85×`) | ~9.0 ms | 42 ms | 284.6 tok/s | 278.7 tok/s | 313.2 tok/s | — | 1,581 / **3,277 tok/s** |
| Sylph FP8 + `DFlash2-INT4` | 43.6 GiB | 2.97M (`2.84×`) | 9.8 ms | 21 ms | 333.3 tok/s | 453.8 tok/s | 516.6–577.2 tok/s | 29,452 tok/s | 1,585 / 1,912 tok/s |
| Sylph NVFP4 + `DFlash2-INT4` (BF16 trunk) | 30.5 GiB | 4.64M (`4.43×`) | 9.3 ms | 19 ms | 345.5 tok/s | 478.9 tok/s | 502.3 tok/s | 33,090 tok/s | 1,712 / 2,343 tok/s |
| **Sylph NVFP4 + Dense-FP8 + VRAM PLE** | 51.9 GiB | 1.88M (`1.79×`) | **7.0 ms** | **19 ms** | **445.1 tok/s** | **628.0 tok/s** | **737.3 tok/s** | **33,644 tok/s** | **1,795** / 1,805 tok/s |

### NVIDIA DGX Spark GB10 (`sm_121a`, 128 GiB Unified Memory, 48 SMs)

| Configuration | GPU Weights | Host RAM Free | KV Pool (`Max Ctx`) | Step | TTFT (Short) | Prose (`thermo`) | Code (`T=0`) | Thinking (`high`) | Prefill (`34K`) | Batch (`×16`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Stock vLLM FP8 (`MTP-3`) | 37.4 GiB | ~60 GiB | 3.30M (`1.0M`) | — | ~250 ms | 40.3 tok/s | 44.7 tok/s | 44.9 tok/s | — | — |
| Sylph Skel-FP8 + `MTP-3` | **6.41 GiB** | 86 GiB | 1.04M (`1.04M`) | ~48 ms | 220 ms | 52.0 tok/s | 56.6 tok/s | 61.1 tok/s | — | — |
| Sylph Skel-FP8 + `DFlash2-INT4` | 8.57 GiB | 70 GiB | 1.88M (`1.0M`) | 56 ms | 123 ms | 59.8 tok/s | 80.2 tok/s | 80.8–89.5 tok/s | 5,165 tok/s | 212.9 tok/s |
| Sylph Resident FP8 + `DFlash2-INT4` | 38.6 GiB | 58 GiB | 2.70M (`1.0M`) | 48.5 ms | 103 ms | 64.7 tok/s | 86.8–92.0 tok/s | 109.7–112.9 tok/s | 5,529 tok/s | 243.2 tok/s |
| Sylph Skel-NVFP4 + Dense-FP8 (1M) | 10.72 GiB | 71 GiB | 1.64M (`1.0M`) | 34.7 ms | 91 ms | 91.9 tok/s | 131.6 tok/s | 159.9 tok/s | 5,843 tok/s | — |
| **Sylph Skel-NVFP4 `--mode lowram`** | **8.31 GiB** | **94 GiB** | 478K (`477K`) | **31.2 ms** | **80 ms** | **101.7 tok/s** | **145.2 tok/s** | **178.9 tok/s** | 5,591 tok/s | — |
| Sylph Resident NVFP4 + Dense-FP8 | 27.9 GiB | 31 GiB | 3.29M (`1.0M`) | 33.9 ms | 81 ms | 93.7 tok/s | 132.6 tok/s | 164.0 tok/s | **6,000 tok/s** | 269.9 tok/s |

---

## Kernel Inventory (`sylph/csrc/`)

| File | Function | Measured Performance (`sm_121a` GB10 / `sm_120a` RTX PRO 6000) |
|---|---|---|
| `fused_moe_nvfp4.cu` | `M=1..16` dedup NVFP4 MoE (`cvt.rn.f16x2.e2m1x2`, `swiz8`, Split-U `down`, CUTLASS swizzled scales) | `221.5–225.8 GB/s` (`8.31 ms/40L`, `95%` roofline) / `1,070–1,105 GB/s` (`1.72 ms/40L`) |
| `fused_moe_fp8.cu` | `M=1..16` dedup `128×128` Block-FP8 MoE (`swiz4` BF16 SMEM, Split-U `down`, `M=1` PDL) | `211.9–216.6 GB/s` / `1,210–1,223 GB/s` (`2.70 ms/40L`) |
| `fused_draft_lm_head.cu` | `M=1..8` TC256 + Split-K per-row FP8 dense linear (`SYLPH_DENSE_FP8=1`) and INT4 DFlash2 drafter | FP8: `250–280 GB/s` / `1,530 GB/s`; INT4 DFlash2: `4.46×` GB10 / `2.94×` RTX PRO 6000 |
| `fused_linear_bi.cu` | 256-bit + `sm_120` TC/Split-K `M=1..8` BF16 batch-invariant linear | `240.1 GB/s` / `1,458 GB/s` |
| `fused_gdn_wy_prefill.cu` | Single-kernel `BT=32` Chunked WY Tensor-Core GDN prefill (`state_v_major`, prefix-cache checkpoints) | `26.8 ms/30L` @ `T=4480` (`3.49×` vs. FLA+ckpt), `cos = 0.999994` |
| `fused_moe_fp8_prefill.cu` | Native Blackwell `mma.sync.m16n8k32` FP8 Tensor-Core grouped-GEMM prefill | `4.5×` on zero-copy mmap / `26.8 ms/40L` on `sm_120` |
| `fused_qwen4_decode_ops.cu` | Fused `M=1..8` HyperConnection (`80×/step`), Shared Expert (`40×/step`), Router TopK (`40×/step`) | `250.4 GB/s` shared expert (`-6.24 ms/step` at `M=8`) |
| `fused_moe_bf16.cu` | `M=1..8` dedup BF16 MoE (`swiz_bf16`) | `235.4 GB/s` |
| `pread_ngram.cpp` | 16-thread OpenMP multi-fd `pread` with `POSIX_FADV_RANDOM` for PLE disk offload | Direct-to-pinned decode gather |

---

## Appendix — Validated Settings Reference

Every setting below is tested on `spark-alpha` (`sm_121a`) and RTX PRO 6000 (`sm_120a`). Expected numbers are directly measured.

| Environment Variable | Valid Values (Default) | Tested Effect on Memory & Speed |
|---|---|---|
| `VLLM_MODEL` | `RadixArk/Qwen4-35B-A3B-NVFP4` *(default)*, `Qwen/Qwen4-35B-A3B-FP8`, `Qwen/Qwen4-35B-A3B` | **NVFP4:** `25.5–27.9 GiB` resident (`8.3–10.7 GiB` skel), `132–179 tok/s` GB10, `628–737 tok/s` RTX PRO 6000. **FP8:** `38.6 GiB` resident (`6.4–8.6 GiB` skel), `80–113 tok/s` GB10, `454–577 tok/s` RTX PRO 6000. **BF16:** `8.94 GiB` skel, `56.2 tok/s` GB10. |
| `SYLPH_SKELETON_ONLY` | `1` *(GB10 default)*, `0` *(RTX PRO 6000 default)* | `1` keeps `0.00 GiB` routed experts in GPU `cudaMalloc` (zero-copy mmap from RAM page cache). On GB10 NVFP4, `1` saves `17.3 GiB` GPU and stays within `0.8 ms/step` of resident (`159.9` vs. `164.0 tok/s`). Do not use `1` on discrete PCIe GPUs (`sm_120`). |
| `SYLPH_DENSE_FP8` | `1` *(`nvfp4`/`lowram`/`resident`)*, `0` *(`fp8`/`mtp`)* | `1` quantizes dense BF16 projections and `lm_head` to per-row FP8 for `M=1..16` decode (`-12.3 ms/step` GB10: `127.5 → 164.0 tok/s`; `-1.59 ms/step` RTX PRO 6000: `502 → 737 tok/s`). `0` keeps the target BF16 trunk untouched. |
| `SYLPH_SPEC_METHOD` | `dflash2` *(default)*, `mtp`, `off` | `dflash2` (`num_spec=7`, `block=8`) delivers peak single-user code and thinking speed (`132–179 tok/s` GB10, `628–737 tok/s` RTX PRO 6000). `mtp` (`num_spec=3`) delivers peak `×64` batching (`3,277 tok/s`, `5.09M` NVFP4 KV on RTX PRO 6000) and `6.41 GiB` 1M-ctx FP8 on GB10. |
| `SYLPH_DRAFT_LM_HEAD` | `int4` *(default)*, `int4_shortlist`, `fp8`, `off` | `int4` covers all `248,320` tokens (`1.17 ms` GB10 / `0.21 ms` RTX PRO 6000) and preserves full multilingual/special-token acceptance. `int4_shortlist` (`65,536` vocab, `0.35 ms` / `0.08 ms`) is faster only for pure English/ASCII; it lowers acceptance on tokens `≥ 65,536`. |
| `SYLPH_DFLASH2_INT4` | `1` *(default)*, `0` | `1` packs DFlash2's 5 dense layers and `fc` to lossless INT4 Tensor Core kernels (`-360 MB` VRAM, `4.46×` faster draft on GB10, `2.94×` on RTX PRO 6000). Target model verification remains exact. |
| `SYLPH_PLE_VRAM` | `1` *(auto on `>=80 GiB` `sm_120` NVFP4)*, `0` | `1` places the `19.07 GiB` FP8 PLE table in GPU VRAM (RTX PRO 6000: `51.9 GiB` weights, `1.88M` KV, `7.0 ms` step, `737.3 tok/s`). `0` keeps PLE in host RAM or NVMe (`4.64M` KV on RTX PRO 6000). |
| `SYLPH_PLE_DISK_OFFLOAD` | `true` *(GB10 default)*, `false` *(RTX PRO 6000 default)* | `true` reads PLE rows directly from disk with 16-thread OpenMP `pread` (`0 GiB` RAM pinned). `false` loads `19.07 GiB` PLE into host RAM (when `SYLPH_PLE_VRAM=0`). |
| `VLLM_KV_CACHE_DTYPE` | `nvfp4` *(`sm_120` default)*, `fp8` *(`sm_121` default)*, `auto` | `nvfp4` doubles KV capacity on `sm_120` (`5.09M` KV with `MTP-3`, `4.64M` with NVFP4+DFlash2). `fp8` fits `1.64M–3.48M` KV on GB10. `auto` uses BF16 KV (`721K–829K` on GB10). |
| `VLLM_GPU_MEM_UTIL` | `0.18` *(`lowram`)*, `0.38` *(GB10 1M skel)*, `0.70` *(GB10 res)*, `0.85` *(RTX PRO 6000)* | Controls pre-allocated KV cache pool. On GB10 NVFP4 skel: `0.18` (with `--max-num-seqs 16`) = `18.5 GiB` GPU / `477K` ctx / `94 GiB` RAM free; `0.38` = `36.2 GiB` GPU / `1.64M` KV (`1M` ctx) / `71 GiB` RAM free. Note: `0.16` fails with default `max-num-seqs=256`. |
| `VLLM_MAX_BATCHED_TOKENS` | `2048` *(`lowram`)*, `4352` *(GB10 default)*, `8192` *(RTX PRO 6000 default)* | Controls prefill chunk size. `2048` lowers startup activation peak by `~4 GiB` (`5,591 tok/s` 34K prefill); `4352` reaches `5,843–6,000 tok/s` on GB10; `8192` reaches `33,644 tok/s` on RTX PRO 6000. |
| `VLLM_EXTRA_ARGS` | `""` *(default)*, `"--language-model-only --max-num-seqs 16"` *(`lowram`)* | `--language-model-only` frees `~0.84 GiB` vision weights. `--max-num-seqs 16` reduces CUDA graph VRAM (`1.55 → 0.51 GiB`) and cuts GB10 step time by `3.5 ms` (`34.7 → 31.2 ms`, lifting thinking `159.9 → 178.9 tok/s`). |
| `SYLPH_DISABLE` | `0` *(default)*, `1` | `1` disables all Sylph hooks and runs unmodified stock vLLM for A/B testing. |

### Official Qwen4-35B-A3B Sampling Defaults

`scripts/launch_vllm_qwen4.sh` applies the official [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) generation defaults automatically via `--override-generation-config`:

| Mode | `reasoning_effort` | `temperature` | `top_p` | `top_k` | `min_p` | `presence_penalty` | `repetition_penalty` | Output Budget |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Thinking** *(default)* | `high` (`low` / `high` / `xhigh`) | `1.0` | `0.95` | `20` | `0.0` | `0.0` | `1.0` | `262,144` tok |
| **Non-Thinking** | `off` (`enable_thinking=False`) | `0.7` | `0.80` | `20` | `0.0` | `1.5` | `1.0` | `131,072` tok |

---

## Benchmark

Run the included end-to-end latency and throughput benchmark against a running server:

```bash
python3 scripts/bench_suite.py --base-url http://127.0.0.1:8003/v1 --model RadixArk/Qwen4-35B-A3B-NVFP4
```

## License

MIT License. See [`LICENSE`](LICENSE).
