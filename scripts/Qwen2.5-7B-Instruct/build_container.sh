#!/bin/sh
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"

GPU_IDS=${GPU_IDS:-0}
MODEL_NAME=${MODEL_NAME:-Qwen/Qwen2.5-7B-Instruct}
PORT=${PORT:-8000}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-2048}
SERVE_MODEL_NAME=${SERVE_MODEL_NAME:-local-model}
EXTRA_ARGS=${EXTRA_ARGS:---gpu-memory-utilization 0.85}
CONTAINER_NAME=${CONTAINER_NAME:-models-api-vllm}
IMAGE_TAG=${IMAGE_TAG:-models-api-deploy:vllm}
SKIP_PULL=${SKIP_PULL:-1}  # Default to skip pulling (use local image or load from file)
USE_RUNTIME_NVIDIA=${USE_RUNTIME_NVIDIA:-0}  # Use NVIDIA runtime if available (0=auto, 1=force nvidia runtime, 2=force --gpus)
HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}  # Hugging Face endpoint (default: use mirror)

usage() {
  echo "Usage: bash scripts/Qwen2.5-7B-Instruct/build_container.sh [options]"
  echo "Options:"
  echo "  --gpus <ids>     GPU IDs (default: 0)"
  echo "  --model <name>   Model name (default: Qwen/Qwen2.5-7B-Instruct)"
  echo "  --port <port>    Port number (default: 8000)"
  echo "  --extra '<args>' Extra vLLM arguments (default: --gpu-memory-utilization 0.85)"
  echo "  --pull           Pull base image from network (default: skip pulling)"
  echo "  --skip-pull      Skip pulling base image (default behavior)"
  echo "  --hf-endpoint <url> Hugging Face endpoint (default: https://hf-mirror.com, use empty to disable)"
  echo "  -h, --help       Show this help"
  echo ""
  echo "Examples:"
  echo "  bash scripts/Qwen2.5-7B-Instruct/build_container.sh                    # Use local image + HF mirror (default)"
  echo "  bash scripts/Qwen2.5-7B-Instruct/build_container.sh --pull             # Pull image from network"
  echo "  bash scripts/Qwen2.5-7B-Instruct/build_container.sh --hf-endpoint ''   # Disable HF mirror (use official)"
  echo "  bash scripts/Qwen2.5-7B-Instruct/build_container.sh --gpus 0 --model Qwen/Qwen2.5-7B-Instruct"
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

# Check and pull base image if needed
BASE_IMAGE="vllm/vllm-openai:latest"
IMAGE_FILE="vllm-base-image.tar"
DOCKERFILE="Dockerfile"

# Helper function to check if image exists
image_exists() {
    docker images --format "{{.Repository}}:{{.Tag}}" | grep -q "^$1$"
}

echo "[+] Checking for base image: ${BASE_IMAGE}"
if ! image_exists "${BASE_IMAGE}"; then
    # Try to load from saved image file first
    if [ -f "${IMAGE_FILE}" ]; then
        echo "[+] Found saved image file: ${IMAGE_FILE}"
        echo "[+] Loading image from file..."
        docker load -i "${IMAGE_FILE}" || echo "[!] Failed to load image from file"
    fi
    
    # If still not found, try to pull (unless skip-pull is set)
    if ! image_exists "${BASE_IMAGE}"; then
        if [ $SKIP_PULL -eq 1 ]; then
            echo "[!] WARNING: Base image not found and --skip-pull is set"
            if image_exists "models-api-deploy:vllm"; then
                echo "[+] Using local models-api-deploy:vllm image with Dockerfile.local"
                DOCKERFILE="Dockerfile.local"
            else
                echo "[!] ERROR: No local base image found"
                echo "[!] Please either:"
                echo "[!]   1. Load image from file: docker load -i ${IMAGE_FILE}"
                echo "[!]   2. Pull image when network is available: docker pull ${BASE_IMAGE}"
                exit 1
            fi
        else
            echo "[+] Pulling base image..."
            if ! docker pull "${BASE_IMAGE}"; then
                echo "[!] ERROR: Failed to pull base image"
                if image_exists "models-api-deploy:vllm"; then
                    echo "[+] Using local models-api-deploy:vllm image with Dockerfile.local as fallback"
                    DOCKERFILE="Dockerfile.local"
                else
                    echo "[!] Please check your network connection or use --skip-pull"
                    exit 1
                fi
            fi
        fi
    fi
fi

# Determine which Dockerfile to use if base image is still not available
if [ "$DOCKERFILE" = "Dockerfile" ] && ! image_exists "${BASE_IMAGE}"; then
    if image_exists "models-api-deploy:vllm"; then
        echo "[+] Using Dockerfile.local with local models-api-deploy:vllm image"
        DOCKERFILE="Dockerfile.local"
    else
        echo "[!] ERROR: Base image ${BASE_IMAGE} not found and no local fallback available"
        exit 1
    fi
fi

if [ ! -f "${DOCKERFILE}" ]; then
    echo "[!] ERROR: ${DOCKERFILE} not found in ${PROJECT_ROOT}"
    echo "[!] Current directory: $(pwd)"
    exit 1
fi

# Build image
echo "[+] Building image: ${IMAGE_TAG} using ${DOCKERFILE}"
docker build -f "${DOCKERFILE}" -t "${IMAGE_TAG}" .

# Stop existing container
echo "[+] Stopping old container if exists: ${CONTAINER_NAME}"
docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

# Run container
echo "[+] Running container with GPU ${GPU_IDS} on port ${PORT}, model: ${MODEL_NAME}"

# Determine GPU runtime flags
HAS_NVIDIA_RUNTIME=0
if docker info 2>/dev/null | grep -qE "Runtimes:.*nvidia"; then
    HAS_NVIDIA_RUNTIME=1
fi

# Build GPU runtime flags based on USE_RUNTIME_NVIDIA setting
USE_RUNTIME_FLAG=""
if [ $USE_RUNTIME_NVIDIA -eq 1 ] && [ $HAS_NVIDIA_RUNTIME -eq 1 ]; then
    USE_RUNTIME_FLAG="--runtime=nvidia"
    echo "[+] Using nvidia runtime (forced, legacy mode)"
elif [ $USE_RUNTIME_NVIDIA -eq 1 ] && [ $HAS_NVIDIA_RUNTIME -eq 0 ]; then
    echo "[!] Warning: nvidia runtime requested but not available, using --gpus flag"
elif [ $USE_RUNTIME_NVIDIA -eq 2 ]; then
    echo "[+] Using --gpus flag (forced)"
elif [ $USE_RUNTIME_NVIDIA -eq 0 ] && [ $HAS_NVIDIA_RUNTIME -eq 1 ]; then
    USE_RUNTIME_FLAG="--runtime=nvidia"
    echo "[+] Using nvidia runtime + --gpus flag (auto-detected, maximum compatibility)"
elif [ $USE_RUNTIME_NVIDIA -eq 0 ]; then
    echo "[+] Using --gpus flag only (auto-detected)"
fi

# Build and run container with GPU support
docker run -d \
  --name "${CONTAINER_NAME}" \
  ${USE_RUNTIME_FLAG:+$USE_RUNTIME_FLAG} \
  --gpus "device=${GPU_IDS}" \
  -e NVIDIA_VISIBLE_DEVICES="${GPU_IDS}" \
  -e DEVICE=gpu \
  -e HF_ENDPOINT="${HF_ENDPOINT}" \
  -p "${PORT}:8000" \
  -e HOST=0.0.0.0 \
  -e PORT=8000 \
  -e MODEL_NAME="${MODEL_NAME}" \
  -e MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
  -e SERVE_MODEL_NAME="${SERVE_MODEL_NAME}" \
  -e EXTRA_ARGS="${EXTRA_ARGS}" \
  -v "${HOME}/.cache/huggingface:/root/.cache/huggingface" \
  "${IMAGE_TAG}"

echo "[+] Container started successfully!"
echo "[+] View logs: docker logs -f ${CONTAINER_NAME}"
echo "[+] Stop container: docker stop ${CONTAINER_NAME}"
