<p align="center">
  <img src="assets/sylph-hero.jpg" alt="Sylph — Blackwell CUDA kernel and zero-copy offloading vLLM plugin" width="100%" />
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Blackwell-sm__120a%20%7C%20sm__121a-76b900" alt="NVIDIA Blackwell sm_120a / sm_121a" />
  <img src="https://img.shields.io/badge/vLLM-Native%20Plugin%20(Zero%20Fork)-6c5ce7" alt="Native vLLM Plugin" />
  <img src="https://img.shields.io/badge/PTXAS-0%20Register%20Spills-00b894" alt="0 Register Spills" />
  <img src="https://img.shields.io/badge/Context-1M%20Native%20(5.09M%20KV)-0984e3" alt="1M Context" />
</p>

# Sylph

**Serve `Qwen4-35B-A3B` at hardware roofline on NVIDIA Blackwell (`sm_120a` & `sm_121a`) — inside stock vLLM, with one command.**

Sylph plugs into official [`vllm/vllm-openai:qwen4`](https://hub.docker.com/r/vllm/vllm-openai) via `vllm.general_plugins` (`sylph_blackwell`). No vLLM fork. No container rebuild.

- **RTX PRO 6000 (96 GB):** **`737.3 tok/s`** thinking (`3.90×` stock vLLM), **`628.0 tok/s`** code, **`33,644 tok/s`** prefill (`34K`), **`3,277 tok/s`** at concurrency `×64`, **`5.09M`** NVFP4 KV pool (`4.85×` at `1M` context).
- **DGX Spark GB10 (128 GB):** **`178.9 tok/s`** thinking (`3.98×` stock vLLM), **`145.2 tok/s`** code, **`101.7 tok/s`** prose, **`6,000 tok/s`** prefill (`34K`), **`283.7 tok/s`** at `×16` — using only **`8.31 GiB` model weights (`18.5 GiB` total GPU, `0 GiB` experts on GPU, `94 GiB` RAM free)**.

---

## One-Click Install

Requirements:
- NVIDIA Blackwell GPU (`sm_120` RTX PRO 6000 / RTX 5090, or `sm_121` DGX Spark GB10), driver `>= 580`
- Docker with the NVIDIA Container Toolkit (`docker --gpus all`)
- `60–80 GiB` free disk space in `HF_CACHE_DIR` (default: `~/.cache/huggingface`)

### Option A — Run Directly

```bash
git clone https://github.com/eelbaz/sylph.git
cd sylph
./install.sh
```

`./install.sh` checks Docker, GPU capability, and disk space, pulls `vllm/vllm-openai:qwen4`, downloads the checkpoint, prepacks experts on first run, compiles the Blackwell kernels, and waits until `http://127.0.0.1:8003/health` responds.

### Option B — Install With Your AI Coding Agent (Copy-Paste Prompt)

<details>
<summary><strong>Click to expand ready-to-paste prompt for Claude Code, Cursor, Codex, or DeepSeek Harness</strong></summary>

```text
Install and start Sylph on this NVIDIA Blackwell machine using https://github.com/eelbaz/sylph.

Follow these steps in order:
1. Check hardware before changing anything: run `nvidia-smi`, `docker info`, and `df -h ~/.cache/huggingface`. Confirm compute capability is 12.0 (RTX PRO 6000 / 5090) or 12.1 (DGX Spark GB10) and at least 60 GiB of disk is free. Stop and report if anything is missing.
2. Clone the repo (`git clone https://github.com/eelbaz/sylph.git && cd sylph`) and read `README.md` and `install.sh`.
3. Ask me which preset I want if I did not specify one:
   - `./install.sh` (default: full 1M context on GB10 10.7 GiB skeleton-only or RTX PRO 6000 737 tok/s)
   - `./install.sh --mode lowram` (DGX Spark lowest RAM: 8.3 GiB weights, 18.5 GiB total GPU, 94 GiB RAM free, 178.9 tok/s)
   - `./install.sh --mode fp8` (untouched BF16 trunk + FP8 experts)
   - `./install.sh --mode mtp` (RTX PRO 6000 x64 high concurrency: 3,277 tok/s, 5.09M KV)
4. Run the selected `./install.sh` command. First boot compiles CUDA kernels (5-10 min); wait for the ready message.
5. Verify `/v1/models` and send one chat completion to `http://127.0.0.1:8003/v1/chat/completions`. Report the model ID, GPU memory, KV cache size, and measured tok/s.
```

</details>

### Verify & Manage

```bash
# Send a live test request
curl http://127.0.0.1:8003/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"RadixArk/Qwen4-35B-A3B-NVFP4","messages":[{"role":"user","content":"What is 19 * 21?"}],"max_tokens":128}'

# Stream logs / stop server
docker logs -f vllm-qwen4
docker rm -f vllm-qwen4
```

---

## Measured, Not Promised

### Head-to-Head vs. Stock vLLM & Published Blackwell Engines

| Engine / System | Hardware | Precision | GPU Weights | Max Context (KV Pool) | Prose (`thermo`) | Code (`T=0`) | Thinking (`high`) | Prefill (`32K–34K`) | Batch (`×16` / `×64`) |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| Stock `vllm-openai:qwen4` (`MTP-3`) | DGX Spark GB10 | BF16 / FP8 | 37.4 GiB | 1.0M (3.30M) | 40.3 tok/s | 44.7 tok/s | 44.9 tok/s | — | — |
| [MiaAI TensorFold](https://mia-ai.net/models/Qwen4-35B-FP8-DGX-Spark) *(Zig fork)* | DGX Spark GB10 | FP8G / FP8 | ~36 GiB | 512K (3.89M) | 79.4 *(think)* | 86.1 tok/s | *(in prose)* | 5,378 tok/s | 233.2 / — |
| [prestonlogan](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark) *(vLLM)* | DGX Spark GB10 | NVFP4 / NVFP4 | ~20 GiB | 262K | 91.6 tok/s | 109.1 tok/s | 103.3 *(agent)* | — | 288.4 *(×8)* |
| **Sylph `--mode lowram`** *(stock vLLM)* | **DGX Spark GB10** | **FP8-row / NVFP4 (`0 GiB` GPU)** | **8.31 GiB** | **477K** (`94 GiB` RAM free) | **101.7 tok/s** | **145.2 tok/s** | **178.9 tok/s** | **5,591 tok/s** | — |
| **Sylph `--mode resident`** *(stock vLLM)* | **DGX Spark GB10** | **FP8-row / NVFP4** | **27.9 GiB** | **1.0M (3.29M)** | **93.7 tok/s** | **132.6 tok/s** | **164.0 tok/s** | **6,000 tok/s** | **269.9** *(283.7 w/ BF16 trunk)* |
| Stock `vllm-openai:qwen4` (`MTP-3`) | RTX PRO 6000 | BF16 / FP8 | 37.5 GiB | 1.0M (2.96M) | 191.3 tok/s | 213.5 tok/s | 188.9 tok/s | — | — |
| [GPUWorks](https://www.zstack.io/brand-news/news/product-news/7092.html) *(vLLM FP8 / NVFP4)* | RTX PRO 6000 | BF16 / FP8–NVFP4 | 37.5 GiB | 1.0M (5.73M) | 175.0 tok/s | — | 535.0 *(NVFP4 peak)* | — | — / 1,800 tok/s |
| **Sylph `--mode mtp`** *(stock vLLM)* | **RTX PRO 6000** | **BF16 / FP8 (Lossless)** | **37.3 GiB** | **1.0M (5.09M)** | **284.6 tok/s** | **278.7 tok/s** | **313.2 tok/s** | — | 1,581 / **3,277 tok/s** |
| **Sylph Default** *(stock vLLM)* | **RTX PRO 6000** | **FP8-row / NVFP4 + VRAM PLE** | **51.9 GiB** | **1.0M (1.88M)** | **445.1 tok/s** | **628.0 tok/s** | **737.3 tok/s** | **33,644 tok/s** | **1,795** / 1,805 tok/s |

---

## Why Sylph

### 1. Drop-In vLLM Plugin — Zero Engine Fork
Sylph registers through `vllm.general_plugins` inside stock `vllm/vllm-openai:qwen4`. You keep the full OpenAI API, Qwen4 tool-call and reasoning parsers, automatic prefix caching (`cached_tokens`), multimodal vision, and `×64` continuous batching (`3,277 tok/s`).

### 2. Skeleton-Only Zero-Copy Offload (`0 GiB` Experts on GPU)
On DGX Spark GB10, routed MoE experts (`17.3 GiB` NVFP4 or `30.8 GiB` FP8) stay out of GPU `cudaMalloc` and stream directly from clean, OS-reclaimable Linux page cache through unified memory. You keep **`70–94 GiB` of host RAM free** while running within **`0.8 ms/step` (`97.7%`)** of full resident speed.

### 3. Nine Zero-Spill Blackwell Kernels (`sm_120a` & `sm_121a`)
- **`fused_moe_nvfp4.cu`:** Native 1-instruction `cvt.rn.f16x2.e2m1x2` + packed `half2` `__hfma2`, `M=1..16` cross-token expert deduplication, `swiz8` SMEM, Split-U 2-stage `down_proj`, and in-place CUTLASS `swizzle_blockscale` decoding (`8.31 ms/40L`, **`95%` GB10 bandwidth**; `1.72 ms/40L`, **`1,105 GB/s`** on RTX PRO 6000).
- **`fused_moe_fp8.cu`:** BF16 XOR-swizzled `swiz4` SMEM (`3×` occupancy), Split-U `down_proj`, and Blackwell PDL (`1,223 GB/s` RTX PRO 6000; `216.6 GB/s` GB10).
- **`fused_draft_lm_head.cu`:** `M=1..8` TC256 + Split-K per-row FP8 dense linear & `lm_head` (`1,530 GB/s` RTX PRO 6000; `280 GB/s` GB10, **`-12.3 ms/step`**) plus lossless INT4 `LOP3+HSUB2` DFlash2 drafter (`4.46×` faster on GB10, `2.94×` on RTX PRO 6000).
- **`fused_gdn_wy_prefill.cu`:** Single-kernel register-resident `BT=32` Chunked WY Tensor-Core GDN prefill with native `state_v_major` and prefix-cache checkpoints (`3.55×` faster than vLLM FLA, `cos = 0.999994`).
- Plus `fused_linear_bi.cu` (`1,458 GB/s`), `fused_moe_fp8_prefill.cu`, `fused_qwen4_decode_ops.cu` (`250.4 GB/s` shared expert & fused HyperConnections), `fused_moe_bf16.cu`, and 16-thread OpenMP `pread_ngram.cpp`.

### 4. Built-In DFlash2 & Official Qwen4 Hyperparameters
Sylph unlocks `RadixArk/Qwen4-35B-A3B-Dflash2` (`block_size=8`, exact `attn_in_next` multi-stream HyperConnection taps, QSA ring capacity divisibility fix) natively inside vLLM and sets the official [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) sampling defaults automatically.

---

## Presets & Lowest-RAM Startup Guide

| Command | Target | GPU Weights / Total GPU | Host RAM Free | Context (`KV Pool`) | Step | Prose (`thermo`) | Code (`T=0`) | Thinking (`high`) |
|---|---|---:|---:|---|---:|---:|---:|---:|
| **`./install.sh --mode lowram`** | DGX Spark GB10 | **8.31 / 18.5 GiB** | **94 GiB** | `477K` (`478K`) | **31.2 ms** | **101.7 tok/s** | **145.2 tok/s** | **178.9 tok/s** |
| **`./install.sh`** *(default)* | DGX Spark GB10 | 10.72 / 36.2 GiB | **71 GiB** | **1.0M** (`1.64M`) | 34.7 ms | 91.9 tok/s | 131.6 tok/s | 159.9 tok/s |
| **`./install.sh`** *(default)* | RTX PRO 6000 | 51.9 / 82 GiB | 64 GiB | **1.0M** (`1.88M`) | **7.0 ms** | **445.1 tok/s** | **628.0 tok/s** | **737.3 tok/s** |
| `./install.sh --mode resident` | DGX Spark GB10 | 27.9 / 76 GiB | 31 GiB | **1.0M** (`3.29M`) | 33.9 ms | 93.7 tok/s | 132.6 tok/s | 164.0 tok/s |
| `./install.sh --mode fp8` | DGX Spark GB10 | 8.57 / 36.6 GiB | 70 GiB | **1.0M** (`1.88M`) | 56.0 ms | 59.8 tok/s | 80.2 tok/s | 80.8–89.5 tok/s |
| `./install.sh --mode fp8` | RTX PRO 6000 | 43.6 / 82 GiB | 64 GiB | **1.0M** (`2.97M`) | 9.8 ms | 333.3 tok/s | 453.8 tok/s | 516.6–577.2 tok/s |
| `./install.sh --mode mtp` | RTX PRO 6000 | 37.3 / 82 GiB | 64 GiB | **1.0M** (`5.09M`) | ~9.0 ms | 284.6 tok/s | 278.7 tok/s | 313.2 *(3,277 ×64)* |

**Lowest lossless FP8 footprint on GB10** (`6.41 GiB` GPU weights, untouched BF16 trunk, full `1.04M` context, `86 GiB` RAM free, `52.0–61.1 tok/s`):

```bash
VLLM_MODEL=Qwen/Qwen4-35B-A3B-FP8 SYLPH_SPEC_METHOD=mtp SYLPH_DENSE_FP8=0 VLLM_GPU_MEM_UTIL=0.25 ./install.sh --mode fp8
```

---

## Appendix — Validated Settings Reference

Every setting below is tested on DGX Spark GB10 (`sm_121a`) and RTX PRO 6000 (`sm_120a`). All numbers are directly measured.

| Environment Variable | Valid Values (Default) | Tested Effect on Memory & Speed |
|---|---|---|
| `VLLM_MODEL` | `RadixArk/Qwen4-35B-A3B-NVFP4` *(default)*, `Qwen/Qwen4-35B-A3B-FP8`, `Qwen/Qwen4-35B-A3B` | **NVFP4:** `8.3–10.7 GiB` skel (`25.5–27.9 GiB` res), `132–179 tok/s` GB10, `628–737 tok/s` RTX PRO 6000. **FP8:** `6.4–8.6 GiB` skel (`38.6 GiB` res), `80–113 tok/s` GB10, `454–577 tok/s` RTX PRO 6000. **BF16:** `8.94 GiB` skel, `56.2 tok/s` GB10. |
| `SYLPH_SKELETON_ONLY` | `1` *(GB10 default)*, `0` *(RTX PRO 6000 default)* | `1` keeps `0.00 GiB` routed experts in GPU `cudaMalloc` (zero-copy mmap from RAM page cache). On GB10 NVFP4, saves `17.3 GiB` GPU within `0.8 ms/step` of resident (`159.9` vs. `164.0 tok/s`). Use `0` on discrete PCIe GPUs (`sm_120`). |
| `SYLPH_DENSE_FP8` | `1` *(`nvfp4`/`lowram`/`resident`)*, `0` *(`fp8`/`mtp`)* | `1` quantizes dense BF16 projections and `lm_head` to per-row FP8 for `M=1..16` decode (`-12.3 ms/step` GB10: `127.5 → 164.0 tok/s`; `-1.59 ms/step` RTX PRO 6000: `502 → 737 tok/s`). `0` keeps the target BF16 trunk untouched. |
| `SYLPH_SPEC_METHOD` | `dflash2` *(default)*, `mtp`, `off` | `dflash2` (`num_spec=7`, `block=8`) maximizes single-user code and thinking speed (`132–179 tok/s` GB10, `628–737 tok/s` RTX PRO 6000). `mtp` (`num_spec=3`) maximizes `×64` batching (`3,277 tok/s`, `5.09M` KV on RTX PRO 6000) and `6.41 GiB` 1M-ctx FP8 on GB10. |
| `SYLPH_DRAFT_LM_HEAD` | `int4` *(default)*, `int4_shortlist`, `fp8`, `off` | `int4` covers all `248,320` tokens (`1.17 ms` GB10 / `0.21 ms` RTX PRO 6000) and preserves full multilingual/special-token acceptance. `int4_shortlist` (`65,536` vocab, `0.35 ms` / `0.08 ms`) reduces acceptance on tokens `≥ 65,536`. |
| `SYLPH_DFLASH2_INT4` | `1` *(default)*, `0` | `1` packs DFlash2's 5 dense layers and `fc` to lossless INT4 Tensor Core kernels (`-360 MB` VRAM, `4.46×` faster draft on GB10, `2.94×` on RTX PRO 6000). Target verification remains exact. |
| `SYLPH_PLE_VRAM` | `1` *(auto on `>=80 GiB` `sm_120` NVFP4)*, `0` | `1` places the `19.07 GiB` FP8 PLE table in GPU VRAM (RTX PRO 6000: `51.9 GiB` weights, `1.88M` KV, `7.0 ms` step, `737.3 tok/s`). `0` keeps PLE in host RAM or NVMe (`4.64M` KV on RTX PRO 6000). |
| `SYLPH_PLE_DISK_OFFLOAD` | `true` *(GB10 default)*, `false` *(RTX PRO 6000 default)* | `true` reads PLE rows from disk with 16-thread OpenMP `pread` (`0 GiB` RAM pinned). `false` loads `19.07 GiB` PLE into host RAM (when `SYLPH_PLE_VRAM=0`). |
| `VLLM_KV_CACHE_DTYPE` | `nvfp4` *(`sm_120` default)*, `fp8` *(`sm_121` default)*, `auto` | `nvfp4` doubles KV capacity on `sm_120` (`5.09M` KV with `MTP-3`, `4.64M` with NVFP4+DFlash2). `fp8` fits `1.64M–3.48M` KV on GB10. `auto` uses BF16 KV (`721K–829K` on GB10). |
| `VLLM_GPU_MEM_UTIL` | `0.18` *(`lowram`)*, `0.38` *(GB10 1M skel)*, `0.70` *(GB10 res)*, `0.85` *(RTX PRO 6000)* | Controls pre-allocated KV cache pool. On GB10 NVFP4 skel: `0.18` (with `--max-num-seqs 16`) = `18.5 GiB` GPU / `477K` ctx / `94 GiB` RAM free; `0.38` = `36.2 GiB` GPU / `1.64M` KV (`1M` ctx) / `71 GiB` RAM free. Note: `0.16` fails with default `max-num-seqs=256`. |
| `VLLM_MAX_BATCHED_TOKENS` | `2048` *(`lowram`)*, `4352` *(GB10 default)*, `8192` *(RTX PRO 6000 default)* | Controls prefill chunk size. `2048` lowers startup activation peak by `~4 GiB` (`5,591 tok/s` 34K prefill); `4352` reaches `5,843–6,000 tok/s` on GB10; `8192` reaches `33,644 tok/s` on RTX PRO 6000. |
| `VLLM_EXTRA_ARGS` | `""` *(default)*, `"--language-model-only --max-num-seqs 16"` *(`lowram`)* | `--language-model-only` frees `~0.84 GiB` vision weights. `--max-num-seqs 16` shrinks CUDA graphs (`1.55 → 0.51 GiB`) and cuts GB10 step time by `3.5 ms` (`34.7 → 31.2 ms`, lifting thinking `159.9 → 178.9 tok/s`). |
| `SYLPH_DISABLE` | `0` *(default)*, `1` | `1` disables all Sylph hooks and runs unmodified stock vLLM for A/B comparison. |

### Official Qwen4-35B-A3B Sampling Defaults

`scripts/launch_vllm_qwen4.sh` sets the official [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) generation defaults automatically via `--override-generation-config`:

| Mode | `reasoning_effort` | `temperature` | `top_p` | `top_k` | `min_p` | `presence_penalty` | `repetition_penalty` | Output Budget |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Thinking** *(default)* | `high` (`low` / `high` / `xhigh`) | `1.0` | `0.95` | `20` | `0.0` | `0.0` | `1.0` | `262,144` tok |
| **Non-Thinking** | `off` (`enable_thinking=False`) | `0.7` | `0.80` | `20` | `0.0` | `1.5` | `1.0` | `131,072` tok |

---

## Benchmark

Run the included end-to-end latency, prefill, and batch benchmark against a running server:

```bash
python3 scripts/bench_suite.py --base-url http://127.0.0.1:8003/v1 --model RadixArk/Qwen4-35B-A3B-NVFP4
```

## Credits

- **Qwen Team** — [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and `Qwen4-35B-A3B-FP8`
- **RadixArk** — [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **vLLM & FlashInfer** — upstream serving stack and Blackwell attention backends
- **TensorBend ([tensorbend.ai](https://tensorbend.ai))** — Blackwell `sm_120a`/`sm_121a` CUDA kernel engineering and zero-copy offloading plugin

## License

MIT License. See [`LICENSE`](LICENSE).
