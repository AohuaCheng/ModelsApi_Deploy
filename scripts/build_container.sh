#!/bin/sh
set -e

cd "$(dirname "$0")/.."

GPU_IDS=${GPU_IDS:-0}
MODEL_NAME=${MODEL_NAME:-Qwen/Qwen2.5-0.5B-Instruct}
PORT=${PORT:-8000}
DTYPE=${DTYPE:-auto}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-2048}
TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-1}
SERVE_MODEL_NAME=${SERVE_MODEL_NAME:-local-model}
EXTRA_ARGS=${EXTRA_ARGS:---gpu-memory-utilization 0.3}
CONTAINER_NAME=${CONTAINER_NAME:-models-api-vllm}
IMAGE_TAG=${IMAGE_TAG:-models-api-deploy:vllm}

USE_CPU=0
USE_RUNTIME_NVIDIA=${USE_RUNTIME_NVIDIA:-0}

usage() {
  echo "Usage: bash scripts/build_container.sh [--gpus <ids>] [--cpu] [--model <name>] [--port <port>] [--serve-name <alias>] [--dtype <auto|bfloat16|float16>] [--extra '<args>'] [--runtime-nvidia]"
  echo "  Default settings: GPU 0, Qwen2.5-0.5B-Instruct, port 8000, gpu-memory-utilization 0.3, max-model-len 2048"
  echo "  Examples:"
  echo "    bash scripts/build_container.sh                    # Use all defaults"
  echo "    bash scripts/build_container.sh --gpus 0,1        # Use multiple GPUs"
  echo "    bash scripts/build_container.sh --cpu             # Use CPU mode"
  echo "    bash scripts/build_container.sh --model Qwen/Qwen2.5-7B-Instruct  # Use larger model"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --gpus)
      GPU_IDS="$2"; shift 2;;
    --model)
      MODEL_NAME="$2"; shift 2;;
    --port)
      PORT="$2"; shift 2;;
    --serve-name)
      SERVE_MODEL_NAME="$2"; shift 2;;
    --dtype)
      DTYPE="$2"; shift 2;;
    --extra)
      EXTRA_ARGS="$2"; shift 2;;
    --cpu)
      USE_CPU=1; shift 1;;
    --runtime-nvidia)
      USE_RUNTIME_NVIDIA=1; shift 1;;
    -h|--help)
      usage; exit 0;;
    *)
      echo "Unknown arg: $1"; usage; exit 1;;
  esac
done

echo "[+] Building image: ${IMAGE_TAG}"
docker build -t "${IMAGE_TAG}" .

echo "[+] Stopping old container if exists: ${CONTAINER_NAME}"
if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
  docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
fi

if [ $USE_CPU -eq 1 ]; then
  echo "[+] Running container in CPU mode on port ${PORT}, model: ${MODEL_NAME}"
  docker run -d \
    --name "${CONTAINER_NAME}" \
    -p "${PORT}:8000" \
    -e HOST=0.0.0.0 \
    -e PORT=8000 \
    -e MODEL_NAME="${MODEL_NAME}" \
    -e DTYPE="${DTYPE}" \
    -e DEVICE=cpu \
    -e MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
    -e TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE}" \
    -e SERVE_MODEL_NAME="${SERVE_MODEL_NAME}" \
    -e EXTRA_ARGS="${EXTRA_ARGS}" \
    -v "${HOME}/.cache/huggingface:/root/.cache/huggingface" \
    "${IMAGE_TAG}"
else
  HAS_NVIDIA_RUNTIME=0
  if docker info 2>/dev/null | grep -qE "Runtimes:.*nvidia"; then HAS_NVIDIA_RUNTIME=1; fi
  if command -v nvidia-smi >/dev/null 2>&1; then :; else
    echo "[!] nvidia-smi not found; ensure NVIDIA drivers are installed on the host." >&2
  fi
  echo "[i] NVIDIA runtime detected: ${HAS_NVIDIA_RUNTIME}, using --runtime-nvidia flag: ${USE_RUNTIME_NVIDIA}"

  echo "[+] Running container with GPUs: ${GPU_IDS} on port ${PORT}, model: ${MODEL_NAME}"
  if [ $HAS_NVIDIA_RUNTIME -eq 1 ] && [ $USE_RUNTIME_NVIDIA -eq 1 ]; then
    docker run -d \
      --name "${CONTAINER_NAME}" \
      --runtime=nvidia \
      -e NVIDIA_VISIBLE_DEVICES="${GPU_IDS}" \
      -p "${PORT}:8000" \
      -e HOST=0.0.0.0 \
      -e PORT=8000 \
      -e MODEL_NAME="${MODEL_NAME}" \
      -e DTYPE="${DTYPE}" \
      -e DEVICE=gpu \
      -e MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
      -e TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE}" \
      -e SERVE_MODEL_NAME="${SERVE_MODEL_NAME}" \
      -e EXTRA_ARGS="${EXTRA_ARGS}" \
      -v "${HOME}/.cache/huggingface:/root/.cache/huggingface" \
      "${IMAGE_TAG}"
  else
    docker run -d \
      --name "${CONTAINER_NAME}" \
      --gpus "device=${GPU_IDS}" \
      -p "${PORT}:8000" \
      -e HOST=0.0.0.0 \
      -e PORT=8000 \
      -e MODEL_NAME="${MODEL_NAME}" \
      -e DTYPE="${DTYPE}" \
      -e DEVICE=gpu \
      -e MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
      -e TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE}" \
      -e SERVE_MODEL_NAME="${SERVE_MODEL_NAME}" \
      -e EXTRA_ARGS="${EXTRA_ARGS}" \
      -v "${HOME}/.cache/huggingface:/root/.cache/huggingface" \
      "${IMAGE_TAG}"
  fi
fi

echo "[+] Following logs (Ctrl+C to stop following, container keeps running)"
docker logs -f "${CONTAINER_NAME}"


