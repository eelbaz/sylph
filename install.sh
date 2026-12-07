#!/usr/bin/env bash
# Sylph one-click installer and launcher for NVIDIA Blackwell (sm_120 / sm_121).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="nvfp4"
PORT="${VLLM_PORT:-8003}"
WAIT_READY=1

usage() {
  cat <<'EOF'
Usage: ./install.sh [OPTIONS]

Options:
  --mode <mode>   Select deployment mode (default: nvfp4):
                    nvfp4     RadixArk/Qwen4-35B-A3B-NVFP4 + Dense-FP8 + DFlash2-INT4
                              (GB10: 10.7 GiB skeleton-only, 160 tok/s, 1M ctx;
                               RTX PRO 6000: resident + VRAM PLE, 737 tok/s, 1M ctx)
                    fp8       Qwen/Qwen4-35B-A3B-FP8 (untouched BF16 trunk) + DFlash2-INT4
                    lowram    Lowest-RAM DGX Spark mode (text-only NVFP4 skeleton-only, ~20 GiB total GPU, ~90 GiB RAM free)
                    resident  RadixArk/Qwen4-35B-A3B-NVFP4 resident + Dense-FP8 (GB10: 164 tok/s)
                    mtp       Qwen/Qwen4-35B-A3B-FP8 + MTP-3 (RTX PRO 6000: 3,277 tok/s x64, 5.09M KV)
  --port <port>   HTTP port for OpenAI-compatible API (default: 8003)
  --no-wait       Return after container starts instead of waiting for /health
  -h, --help      Show this help message
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE="${2:?missing value for --mode}"; shift 2 ;;
    --port) PORT="${2:?missing value for --port}"; shift 2 ;;
    --no-wait) WAIT_READY=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

case "$MODE" in
  nvfp4)
    export VLLM_MODEL="${VLLM_MODEL:-RadixArk/Qwen4-35B-A3B-NVFP4}"
    export SYLPH_DENSE_FP8="${SYLPH_DENSE_FP8:-1}"
    export SYLPH_SPEC_METHOD="${SYLPH_SPEC_METHOD:-dflash2}"
    ;;
  fp8)
    export VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
    export SYLPH_DENSE_FP8="${SYLPH_DENSE_FP8:-0}"
    export SYLPH_SPEC_METHOD="${SYLPH_SPEC_METHOD:-dflash2}"
    ;;
  lowram)
    export VLLM_MODEL="${VLLM_MODEL:-RadixArk/Qwen4-35B-A3B-NVFP4}"
    export SYLPH_SKELETON_ONLY=1
    export SYLPH_DENSE_FP8="${SYLPH_DENSE_FP8:-1}"
    export SYLPH_SPEC_METHOD="${SYLPH_SPEC_METHOD:-dflash2}"
    export VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.18}"
    export VLLM_MAX_BATCHED_TOKENS="${VLLM_MAX_BATCHED_TOKENS:-2048}"
    export VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:---language-model-only --max-num-seqs 16}"
    ;;
  resident)
    export VLLM_MODEL="${VLLM_MODEL:-RadixArk/Qwen4-35B-A3B-NVFP4}"
    export SYLPH_SKELETON_ONLY=0
    export SYLPH_DENSE_FP8="${SYLPH_DENSE_FP8:-1}"
    export SYLPH_SPEC_METHOD="${SYLPH_SPEC_METHOD:-dflash2}"
    ;;
  mtp)
    export VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
    export SYLPH_DENSE_FP8="${SYLPH_DENSE_FP8:-0}"
    export SYLPH_SPEC_METHOD="mtp"
    ;;
  *)
    echo "ERROR: Invalid --mode '$MODE'. Use nvfp4, fp8, resident, or mtp." >&2
    exit 1
    ;;
esac

export VLLM_PORT="$PORT"
export SYLPH_WAIT_READY="$WAIT_READY"
exec bash "${SCRIPT_DIR}/scripts/launch_vllm_qwen4.sh"
