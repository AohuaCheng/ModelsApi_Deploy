#!/bin/sh
set -e

cd "$(dirname "$0")/.."

GPU_IDS=${GPU_IDS:-0,1,2,3,4,5,6,7}  # 默认用八张卡跑 70B 模型，可通过 --gpus 覆盖
MODEL_NAME=${MODEL_NAME:-kosbu/Llama-3.3-70B-Instruct-AWQ}  # AWQ量化版本
PORT=${PORT:-8000}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-2048}
SERVE_MODEL_NAME=${SERVE_MODEL_NAME:-local-llama3-70b-awq}
# 默认多卡 + AWQ量化 + 优化性能配置
# AWQ量化可将模型权重从17.5GB降至8-9GB/卡，适合RTX 3090
# 优化策略（基于测试结果）：
# 1. quantization=awq_marlin：使用 Marlin 内核的 AWQ 实现，比标准 awq 快 20-40%（关键优化）
# 2. max-num-seqs=96：配合 2048 的 MAX_MODEL_LEN，避免显存碎片化
# 注意：RTX 3090 不支持 fp8，kv-cache-dtype 使用默认值（fp16）
EXTRA_ARGS=${EXTRA_ARGS:---quantization awq_marlin --gpu-memory-utilization 0.85 --tensor-parallel-size 8 --max-num-seqs 96 --enable-chunked-prefill}
CONTAINER_NAME=${CONTAINER_NAME:-models-api-vllm-llama3-70b-awq}
IMAGE_TAG=${IMAGE_TAG:-vllm/vllm-openai:latest}  # 直接使用官方 vLLM 镜像
SKIP_PULL=${SKIP_PULL:-1}  # Default to skip pulling (0=pull image, 1=let Docker auto-pull if needed)
USE_RUNTIME_NVIDIA=${USE_RUNTIME_NVIDIA:-0}  # Use NVIDIA runtime if available (0=auto, 1=force nvidia runtime, 2=force --gpus)
HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}  # Hugging Face endpoint (default: use mirror)
HF_TOKEN=${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN}}  # Hugging Face token (required for gated models like Llama)

usage() {
  echo "Usage: bash scripts/Llama-3.3-70B-Instruct-AWQ/build_container.sh [options]"
  echo "Options:"
  echo "  --gpus <ids>     GPU IDs (default: 0,1,2,3,4,5,6,7)"
  echo "  --model <name>   Model name (default: kosbu/Llama-3.3-70B-Instruct-AWQ)"
  echo "  --port <port>    Port number (default: 8000)"
  echo "  --extra '<args>' Extra vLLM arguments (default: --quantization awq --gpu-memory-utilization 0.75 --tensor-parallel-size 8 --max-num-seqs 128)"
  echo "  --pull           Pull vLLM image from network (default: skip pulling)"
  echo "  --skip-pull      Skip pulling vLLM image (default behavior)"
  echo "  --hf-endpoint <url> Hugging Face endpoint (default: https://hf-mirror.com, use empty to disable)"
  echo "  --hf-token <token> Hugging Face token (required for gated models, can also set HF_TOKEN env var)"
  echo "  -h, --help       Show this help"
  echo ""
  echo "Examples:"
  echo "  bash scripts/Llama-3.3-70B-Instruct-AWQ/build_container.sh"
  echo "  bash scripts/Llama-3.3-70B-Instruct-AWQ/build_container.sh --gpus 0,1,2,3,4,5,6,7"
  echo "  bash scripts/Llama-3.3-70B-Instruct-AWQ/build_container.sh --hf-token hf_xxxxx"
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
    --hf-token)
      HF_TOKEN="$2"; shift 2;;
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
VLLM_CMD="--model ${MODEL_NAME} --host 0.0.0.0 --port 8000 --max-model-len ${MAX_MODEL_LEN} ${EXTRA_ARGS}"

# Add Hugging Face token if provided (required for gated models)
if [ -n "${HF_TOKEN}" ]; then
    echo "[+] Using Hugging Face token for gated model access"
else
    echo "[!] Warning: No Hugging Face token provided. Llama models are gated and may require authentication."
fi

# Build and run container with GPU support
# Note: vLLM image uses command line args, not environment variables for model config
# Model cache is mounted from /data3/models (where the model is already downloaded)
# Disable hf_transfer to avoid download errors and prefer local cache
if [ -n "${USE_RUNTIME_FLAG}" ]; then
    if [ -n "${HF_TOKEN}" ]; then
        docker run -d \
          --name "${CONTAINER_NAME}" \
          ${USE_RUNTIME_FLAG} \
          -e NVIDIA_VISIBLE_DEVICES="${GPU_IDS}" \
          -e CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
          -e HF_ENDPOINT="${HF_ENDPOINT}" \
          -e HF_HUB_ENDPOINT="${HF_ENDPOINT}" \
          -e HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}" \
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
    fi
else
    if [ -n "${HF_TOKEN}" ]; then
        docker run -d \
          --name "${CONTAINER_NAME}" \
          ${USE_GPUS_FLAG} \
          -e NVIDIA_VISIBLE_DEVICES="${GPU_IDS}" \
          -e CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
          -e HF_ENDPOINT="${HF_ENDPOINT}" \
          -e HF_HUB_ENDPOINT="${HF_ENDPOINT}" \
          -e HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}" \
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
fi

echo "[+] Container started successfully!"
echo "[+] View logs: docker logs -f ${CONTAINER_NAME}"
echo "[+] Stop container: docker stop ${CONTAINER_NAME}"

