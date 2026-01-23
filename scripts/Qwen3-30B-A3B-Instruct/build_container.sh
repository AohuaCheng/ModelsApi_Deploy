#!/bin/sh
set -e

cd "$(dirname "$0")/.."

GPU_IDS=${GPU_IDS:-0,1,2,3,4,5,6,7}  # 默认用八张卡跑 30B A3B MoE，可通过 --gpus 覆盖
MODEL_NAME=${MODEL_NAME:-Qwen/Qwen3-30B-A3B-Instruct-2507}
PORT=${PORT:-8000}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
SERVE_MODEL_NAME=${SERVE_MODEL_NAME:-local-qwen3-30b}
# 默认多卡 + 合理显存利用率，可通过 --extra 覆盖
EXTRA_ARGS=${EXTRA_ARGS:---gpu-memory-utilization 0.85 --tensor-parallel-size 8}
CONTAINER_NAME=${CONTAINER_NAME:-models-api-vllm-qwen3-30b}
IMAGE_TAG=${IMAGE_TAG:-vllm/vllm-openai:latest}  # 直接使用官方 vLLM 镜像
SKIP_PULL=${SKIP_PULL:-1}  # Default to skip pulling (0=pull image, 1=let Docker auto-pull if needed)
USE_RUNTIME_NVIDIA=${USE_RUNTIME_NVIDIA:-0}  # Use NVIDIA runtime if available (0=auto, 1=force nvidia runtime, 2=force --gpus)
HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}  # Hugging Face endpoint (default: use mirror)

usage() {
  echo "Usage: bash scripts/Qwen3-30B-A3B-Instruct/build_container.sh [options]"
  echo "Options:"
  echo "  --gpus <ids>     GPU IDs (default: 0,1,2,3,4,5,6,7)"
  echo "  --model <name>   Model name (default: Qwen/Qwen3-30B-A3B-Instruct-2507)"
  echo "  --port <port>    Port number (default: 8000)"
  echo "  --extra '<args>' Extra vLLM arguments (default: --gpu-memory-utilization 0.85 --tensor-parallel-size 8)"
  echo "  --pull           Pull vLLM image from network (default: skip pulling)"
  echo "  --skip-pull      Skip pulling vLLM image (default behavior)"
  echo "  --hf-endpoint <url> Hugging Face endpoint (default: https://hf-mirror.com, use empty to disable)"
  echo "  -h, --help       Show this help"
  echo ""
  echo "Examples:"
  echo "  bash scripts/Qwen3-30B-A3B-Instruct/build_container.sh"
  echo "  bash scripts/Qwen3-30B-A3B-Instruct/build_container.sh --gpus 0,1,2,3,4,5,6,7"
  echo "  bash scripts/Qwen3-30B-A3B-Instruct/build_container.sh --model Qwen/Qwen3-30B-A3B-Instruct-2507"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --gpus)
      GPU_IDS="$2"; shift 2;;
    --model)
      MODEL_NAME="$2"; shift 2;;
    --port)
      PORT="$2"; shift 2;;
    --extra)
      EXTRA_ARGS="$2"; shift 2;;
    --pull)
      SKIP_PULL=0; shift 1;;
    --skip-pull)
      SKIP_PULL=1; shift 1;;
    --hf-endpoint)
      HF_ENDPOINT="$2"; shift 2;;
    -h|--help)
      usage; exit 0;;
    *)
      echo "Unknown option: $1"
      usage; exit 1;;
  esac
done

# Optionally pull vLLM image (no custom Dockerfile build)
if [ $SKIP_PULL -eq 0 ]; then
  echo "[+] Pulling image: ${IMAGE_TAG}"
  if ! docker pull "${IMAGE_TAG}"; then
    echo "[!] ERROR: Failed to pull image: ${IMAGE_TAG}"
    exit 1
  fi
fi

# Stop existing container
echo "[+] Stopping old container if exists: ${CONTAINER_NAME}"
docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

# Run container
echo "[+] Running container with GPU ${GPU_IDS} on port ${PORT}, model: ${MODEL_NAME}"

# Determine GPU runtime flags
# Use --gpus all and NVIDIA_VISIBLE_DEVICES to avoid CUDA compatibility issues
HAS_NVIDIA_RUNTIME=0
if docker info 2>/dev/null | grep -qE "Runtimes:.*nvidia"; then
    HAS_NVIDIA_RUNTIME=1
fi

# Build GPU runtime flags based on USE_RUNTIME_NVIDIA setting
# Note: --runtime=nvidia and --gpus cannot be used together
USE_RUNTIME_FLAG=""
USE_GPUS_FLAG=""
if [ $USE_RUNTIME_NVIDIA -eq 1 ] && [ $HAS_NVIDIA_RUNTIME -eq 1 ]; then
    USE_RUNTIME_FLAG="--runtime=nvidia"
    USE_GPUS_FLAG=""
    echo "[+] Using nvidia runtime only (forced, legacy mode)"
elif [ $USE_RUNTIME_NVIDIA -eq 1 ] && [ $HAS_NVIDIA_RUNTIME -eq 0 ]; then
    USE_RUNTIME_FLAG=""
    USE_GPUS_FLAG="--gpus all"
    echo "[!] Warning: nvidia runtime requested but not available, using --gpus all with NVIDIA_VISIBLE_DEVICES=${GPU_IDS}"
elif [ $USE_RUNTIME_NVIDIA -eq 2 ]; then
    USE_RUNTIME_FLAG=""
    USE_GPUS_FLAG="--gpus all"
    echo "[+] Using --gpus all (forced) with NVIDIA_VISIBLE_DEVICES=${GPU_IDS}"
elif [ $USE_RUNTIME_NVIDIA -eq 0 ] && [ $HAS_NVIDIA_RUNTIME -eq 1 ]; then
    # Prefer --runtime=nvidia when available to avoid --gpus DeviceIDs incompat issues
    USE_RUNTIME_FLAG="--runtime=nvidia"
    USE_GPUS_FLAG=""
    echo "[+] Using nvidia runtime (auto-detected, recommended)"
else
    USE_RUNTIME_FLAG=""
    USE_GPUS_FLAG="--gpus all"
    echo "[+] Using --gpus all (auto-detected) with NVIDIA_VISIBLE_DEVICES=${GPU_IDS}"
fi

# Build vLLM command arguments
# vLLM official image expects model name and args as command line arguments, not env vars
# Add --trust-remote-code for Qwen3 MoE model compatibility
VLLM_CMD="--model ${MODEL_NAME} --host 0.0.0.0 --port 8000 --max-model-len ${MAX_MODEL_LEN} --trust-remote-code ${EXTRA_ARGS}"

# Build and run container with GPU support
# Note: vLLM image uses command line args, not environment variables for model config
# Add CUDA compatibility environment variables to avoid Error 804
# Disable hf_transfer to avoid download errors and prefer local cache
if [ -n "${USE_RUNTIME_FLAG}" ]; then
    docker run -d \
      --name "${CONTAINER_NAME}" \
      ${USE_RUNTIME_FLAG} \
      -e NVIDIA_VISIBLE_DEVICES="${GPU_IDS}" \
      -e CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
      -e HF_ENDPOINT="${HF_ENDPOINT}" \
      -e HF_HUB_ENDPOINT="${HF_ENDPOINT}" \
      -e HF_HUB_ENABLE_HF_TRANSFER=0 \
      -e TRANSFORMERS_OFFLINE=0 \
      -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
      -e CUDA_LAUNCH_BLOCKING=1 \
      -e TORCH_USE_CUDA_DSA=1 \
      -p "${PORT}:8000" \
      --ipc=host \
      -v "/data3/models:/root/.cache/huggingface" \
      "${IMAGE_TAG}" \
      ${VLLM_CMD}
else
    docker run -d \
      --name "${CONTAINER_NAME}" \
      ${USE_GPUS_FLAG} \
      -e NVIDIA_VISIBLE_DEVICES="${GPU_IDS}" \
      -e CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
      -e HF_ENDPOINT="${HF_ENDPOINT}" \
      -e HF_HUB_ENDPOINT="${HF_ENDPOINT}" \
      -e HF_HUB_ENABLE_HF_TRANSFER=0 \
      -e TRANSFORMERS_OFFLINE=0 \
      -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
      -e CUDA_LAUNCH_BLOCKING=1 \
      -e TORCH_USE_CUDA_DSA=1 \
      -p "${PORT}:8000" \
      --ipc=host \
      -v "/data3/models:/root/.cache/huggingface" \
      "${IMAGE_TAG}" \
      ${VLLM_CMD}
fi

echo "[+] Container started successfully!"
echo "[+] View logs: docker logs -f ${CONTAINER_NAME}"
echo "[+] Stop container: docker stop ${CONTAINER_NAME}"


