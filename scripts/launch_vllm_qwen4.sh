#!/usr/bin/env bash
# Reproducible launcher for Sylph (native vllm.general_plugins `sylph_blackwell`).
# Supports NVIDIA DGX Spark (GB10, sm_121) and RTX PRO 6000 / RTX 5090 (sm_120).
set -euo pipefail

die() { echo "ERROR: $*" >&2; exit 1; }

command -v docker >/dev/null 2>&1 || die "docker is not installed. Install Docker and the NVIDIA Container Toolkit."
docker info >/dev/null 2>&1 || die "Docker daemon is not reachable. Start Docker or add your user to the docker group."
command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi is not found. Install an NVIDIA Blackwell driver (>= 580)."

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)"
GPU_CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ' || true)"
GPU_VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || echo 0)"
CUDA_ARCH="${TORCH_CUDA_ARCH_LIST:-$GPU_CAP}"
case "$CUDA_ARCH" in
  12.0|12.1) ;;
  *) die "Unsupported GPU compute capability '${CUDA_ARCH:-unknown}' (${GPU_NAME:-none}). Sylph requires NVIDIA Blackwell (sm_120 or sm_121)." ;;
esac

PORT="${VLLM_PORT:-8003}"
CONTAINER="${VLLM_CONTAINER:-vllm-qwen4}"
IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:qwen4}"
MODEL="${VLLM_MODEL:-RadixArk/Qwen4-35B-A3B-NVFP4}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SYLPH_DIR="${SYLPH_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
HF_CACHE_DIR="${HF_CACHE_DIR:-$HOME/.cache/huggingface}"
EXT_CACHE="${EXT_CACHE:-$HOME/.cache/sylph_ext_cache}"
FP8_PREPACK_DIR="${SYLPH_FP8_PREPACK_DIR:-${SYLPH_DIR}/artifacts/qwen4-fp8-experts}"
NVFP4_PREPACK_DIR="${SYLPH_NVFP4_PREPACK_DIR:-${SYLPH_DIR}/artifacts/qwen4-nvfp4-experts}"
WAIT_READY="${SYLPH_WAIT_READY:-0}"

SPEC_METHOD="${SYLPH_SPEC_METHOD:-dflash2}"   # dflash2 | mtp | off
DRAFT_LM="${SYLPH_DRAFT_LM_HEAD:-int4}"       # int4 (full 248K vocab) | int4_shortlist | fp8 | off

# Auto-detect optimal defaults per Blackwell architecture.
if [ "$CUDA_ARCH" = "12.0" ]; then
  DEFAULT_SKELETON_ONLY="0"
  DEFAULT_PLE_DISK_OFFLOAD="false"
  DEFAULT_BATCHED_TOKENS="8192"
  DEFAULT_KV_DTYPE="nvfp4"
  DEFAULT_UTIL="0.85"
  if [ "${GPU_VRAM_MIB:-0}" -ge 80000 ] && [[ "$MODEL" == *NVFP4* ]]; then
    DEFAULT_PLE_VRAM="1"
  else
    DEFAULT_PLE_VRAM="0"
  fi
else
  DEFAULT_SKELETON_ONLY="1"
  DEFAULT_PLE_DISK_OFFLOAD="true"
  DEFAULT_PLE_VRAM="0"
  DEFAULT_BATCHED_TOKENS="4352"
  DEFAULT_KV_DTYPE="fp8"
  if [ "${SYLPH_SKELETON_ONLY:-$DEFAULT_SKELETON_ONLY}" = "1" ]; then
    if [ "$SPEC_METHOD" = "dflash2" ]; then DEFAULT_UTIL="0.38"; else DEFAULT_UTIL="0.25"; fi
  else
    DEFAULT_UTIL="0.70"
  fi
fi

SKELETON_ONLY="${SYLPH_SKELETON_ONLY:-$DEFAULT_SKELETON_ONLY}"
PLE_VRAM="${SYLPH_PLE_VRAM:-$DEFAULT_PLE_VRAM}"
if [ "$PLE_VRAM" = "1" ]; then
  PLE_CPU_OFFLOAD="false"
  PLE_DISK_OFFLOAD="false"
else
  PLE_CPU_OFFLOAD="true"
  PLE_DISK_OFFLOAD="${SYLPH_PLE_DISK_OFFLOAD:-$DEFAULT_PLE_DISK_OFFLOAD}"
fi
DENSE_FP8="${SYLPH_DENSE_FP8:-0}"
MAX_BATCHED_TOKENS="${VLLM_MAX_BATCHED_TOKENS:-$DEFAULT_BATCHED_TOKENS}"
KV_DTYPE="${VLLM_KV_CACHE_DTYPE:-$DEFAULT_KV_DTYPE}"
GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-$DEFAULT_UTIL}"

# Speculative decoding configuration.
if [ "$SPEC_METHOD" = "dflash2" ]; then
  DFLASH_MODEL="${SYLPH_DFLASH_MODEL:-RadixArk/Qwen4-35B-A3B-Dflash2}"
  NUM_SPEC="${VLLM_NUM_SPEC_TOKENS:-7}"
  SPEC_FLAG="--speculative-config '{\"method\":\"dflash\",\"model\":\"${DFLASH_MODEL}\",\"num_speculative_tokens\":${NUM_SPEC},\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\"}'"
elif [ "$SPEC_METHOD" = "mtp" ]; then
  NUM_SPEC="${VLLM_NUM_SPEC_TOKENS:-3}"
  SPEC_FLAG="--speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPEC},\"index_share_for_mtp_iteration\":true}'"
else
  SPEC_FLAG=""
fi

if [ "$SKELETON_ONLY" = "1" ]; then
  COMP_FLAG="--compilation-config '{\"max_prefill_cudagraph_capture_tokens\":16}'"
else
  COMP_FLAG=""
fi

if [ "${SYLPH_DISABLE:-0}" = "1" ]; then
  DG_FLAG=""
else
  DG_FLAG="-e VLLM_USE_DEEP_GEMM=0 -e VLLM_MOE_USE_DEEP_GEMM=0"
fi

if [ "$KV_DTYPE" = "fp8" ] || [ "$KV_DTYPE" = "nvfp4" ]; then
  IDX_FLAG="--attention-config.indexer_kv_dtype fp8"
else
  IDX_FLAG=""
fi

HF_TOKEN_ENV=""
if [ -n "${HF_TOKEN:-}" ]; then
  HF_TOKEN_ENV="-e HF_TOKEN=${HF_TOKEN}"
fi

EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}"
mkdir -p "$HF_CACHE_DIR" "$EXT_CACHE"

# Check available disk space before download or prepack.
AVAIL_GB="$(df -BG "$HF_CACHE_DIR" | awk 'NR==2 {gsub(/G/,"",$4); print $4}')"
if [ "${AVAIL_GB:-0}" -lt 60 ]; then
  echo "WARNING: Only ${AVAIL_GB} GiB free in ${HF_CACHE_DIR}. Downloading Qwen4-35B-A3B requires 50-75 GiB." >&2
fi

# Pull the vLLM container image if not present locally.
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "Pulling Docker image ${IMAGE}..."
  docker pull "$IMAGE"
fi

docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

PREPACK_MOUNT=""
if [ "$SKELETON_ONLY" = "1" ] && [[ "$MODEL" == *NVFP4* ]]; then
  if [ -L "$NVFP4_PREPACK_DIR" ]; then
    NVFP4_PREPACK_DIR="$(readlink -f "$NVFP4_PREPACK_DIR")"
  fi
  mkdir -p "$NVFP4_PREPACK_DIR"
  if ! ls "$NVFP4_PREPACK_DIR"/*.safetensors >/dev/null 2>&1; then
    echo "Prepacking NVFP4 experts into ${NVFP4_PREPACK_DIR} (one-time, ~20s)..."
    docker run --rm \
      ${HF_TOKEN_ENV} \
      -v "${HF_CACHE_DIR}:/root/.cache/huggingface" \
      -v "${SYLPH_DIR}:/sylph" \
      -v "${NVFP4_PREPACK_DIR}:/sylph_nvfp4_prepack" \
      --entrypoint bash "$IMAGE" -lc "
        set -e
        python3 -m pip install --no-deps --no-build-isolation --no-cache-dir -q -e /sylph
        python3 -c 'from huggingface_hub import snapshot_download; snapshot_download(\"${MODEL}\")'
        python3 /sylph/scripts/prepack_qwen4_nvfp4_experts.py '' /sylph_nvfp4_prepack
        chmod -R a+rX /sylph_nvfp4_prepack 2>/dev/null || true
      "
  fi
  PREPACK_MOUNT="-v ${NVFP4_PREPACK_DIR}:/sylph_nvfp4_prepack:ro -e SYLPH_NVFP4_PREPACK_DIR=/sylph_nvfp4_prepack"
elif [ "$SKELETON_ONLY" = "1" ] && [[ "$MODEL" == *FP8* ]]; then
  if [ -L "$FP8_PREPACK_DIR" ]; then
    FP8_PREPACK_DIR="$(readlink -f "$FP8_PREPACK_DIR")"
  fi
  mkdir -p "$FP8_PREPACK_DIR"
  if ! ls "$FP8_PREPACK_DIR"/*.safetensors >/dev/null 2>&1; then
    echo "Prepacking FP8 experts into ${FP8_PREPACK_DIR} (one-time, ~30s)..."
    docker run --rm \
      ${HF_TOKEN_ENV} \
      -v "${HF_CACHE_DIR}:/root/.cache/huggingface" \
      -v "${SYLPH_DIR}:/sylph" \
      -v "${FP8_PREPACK_DIR}:/sylph_prepack" \
      --entrypoint bash "$IMAGE" -lc "
        set -e
        python3 -m pip install --no-deps --no-build-isolation --no-cache-dir -q -e /sylph
        python3 -c 'from huggingface_hub import snapshot_download; snapshot_download(\"${MODEL}\")'
        python3 /sylph/scripts/prepack_qwen4_fp8_experts.py '' /sylph_prepack
        chmod -R a+rX /sylph_prepack 2>/dev/null || true
      "
  fi
  PREPACK_MOUNT="-v ${FP8_PREPACK_DIR}:/sylph_prepack:ro -e SYLPH_FP8_PREPACK_DIR=/sylph_prepack"
elif [ -d "$FP8_PREPACK_DIR" ]; then
  FP8_PREPACK_DIR="$(readlink -f "$FP8_PREPACK_DIR" 2>/dev/null || echo "$FP8_PREPACK_DIR")"
  PREPACK_MOUNT="-v ${FP8_PREPACK_DIR}:/sylph_prepack:ro -e SYLPH_FP8_PREPACK_DIR=/sylph_prepack"
fi

echo "Starting ${CONTAINER} on ${GPU_NAME} (sm_${CUDA_ARCH//./}): model=${MODEL}, spec=${SPEC_METHOD}, skel=${SKELETON_ONLY}, dense_fp8=${DENSE_FP8}, ple_vram=${PLE_VRAM}, kv=${KV_DTYPE}, port=${PORT}"

docker run -d --name "$CONTAINER" --gpus all --privileged --ipc=host --network=host \
  --restart unless-stopped \
  ${HF_TOKEN_ENV} \
  -v "${HF_CACHE_DIR}:/root/.cache/huggingface" \
  -v "${SYLPH_DIR}:/sylph" \
  -v "${EXT_CACHE}:/tmp/sylph_ext_cache" \
  ${PREPACK_MOUNT} \
  -e VLLM_ENGINE_READY_TIMEOUT_S=1800 \
  -e TORCH_CUDA_ARCH_LIST="${CUDA_ARCH}" \
  -e SYLPH_DISABLE="${SYLPH_DISABLE:-0}" \
  -e SYLPH_SKELETON_ONLY="${SKELETON_ONLY}" \
  -e SYLPH_PLE="${SYLPH_PLE:-1}" \
  -e SYLPH_LINEAR="${SYLPH_LINEAR:-1}" \
  -e SYLPH_DENSE_FP8="${DENSE_FP8}" \
  -e SYLPH_MOE="${SYLPH_MOE:-1}" \
  -e SYLPH_DRAFT_LM_HEAD="${DRAFT_LM}" \
  -e SYLPH_QSA_SM12X="${SYLPH_QSA_SM12X:-1}" \
  -e SYLPH_FUSED_HC="${SYLPH_FUSED_HC:-1}" \
  -e SYLPH_FUSED_SHARED="${SYLPH_FUSED_SHARED:-1}" \
  ${DG_FLAG} \
  --entrypoint bash \
  "$IMAGE" -lc "
    set -e
    python3 -m pip install --no-deps --no-build-isolation --no-cache-dir -q -e /sylph
    python3 -c 'import sylph.vllm_plugin as p; built = p.precompile_all(); print(\"sylph_blackwell precompiled:\", built)'
    chmod -R a+rwX /tmp/sylph_ext_cache 2>/dev/null || true
    exec vllm serve ${MODEL} \
      --port ${PORT} \
      --dtype bfloat16 \
      --kv-cache-dtype ${KV_DTYPE} \
      ${IDX_FLAG} \
      --trust-remote-code \
      --enable-prefix-caching \
      --enable-prompt-tokens-details \
      --tensor-parallel-size 1 \
      --max-model-len auto \
      --max-num-batched-tokens ${MAX_BATCHED_TOKENS} \
      --gpu-memory-utilization ${GPU_MEM_UTIL} \
      --disable-flashinfer-autotune \
      --engram-config '{\"cpu_offload\":${PLE_CPU_OFFLOAD},\"disk_offload\":${PLE_DISK_OFFLOAD}}' \
      --enable-auto-tool-choice \
      --tool-call-parser qwen4 \
      --reasoning-parser qwen4 \
      --override-generation-config '{\"temperature\":1.0,\"top_p\":0.95,\"top_k\":20,\"min_p\":0.0,\"presence_penalty\":0.0,\"repetition_penalty\":1.0}' \
      ${SPEC_FLAG} \
      ${COMP_FLAG} \
      ${EXTRA_ARGS}
  " >/dev/null

if [ "$WAIT_READY" = "1" ]; then
  echo "Waiting for http://127.0.0.1:${PORT}/health (first run compiles CUDA kernels and takes 5-10 min)..."
  for i in $(seq 1 300); do
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      echo ""
      echo "Sylph is ready at http://127.0.0.1:${PORT}/v1"
      echo "Model: ${MODEL}"
      echo "Logs:  docker logs -f ${CONTAINER}"
      exit 0
    fi
    st="$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null || echo false)"
    restarts="$(docker inspect -f '{{.RestartCount}}' "$CONTAINER" 2>/dev/null || echo 0)"
    if [ "$st" != "true" ] || [ "${restarts:-0}" -gt 0 ]; then
      echo "ERROR: Container ${CONTAINER} failed during startup (restarts=${restarts}). Last 40 log lines:" >&2
      docker logs --tail 40 "$CONTAINER" >&2
      exit 1
    fi
    sleep 3
  done
  die "Timed out waiting for http://127.0.0.1:${PORT}/health. Inspect with: docker logs ${CONTAINER}"
fi
