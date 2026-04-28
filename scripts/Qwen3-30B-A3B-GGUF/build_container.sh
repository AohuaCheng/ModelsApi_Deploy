#!/bin/sh
set -e

cd "$(dirname "$0")/.."

GPU_IDS=${GPU_IDS:-0,1,2,3,4,5,6,7}
# 若宿主机本地已有 GGUF 文件，优先直接加载，避免再次走 HF 下载/解析仓库量化档。
LOCAL_MODEL_PATH_HOST_DEFAULT="/data3/models/local/Qwen3-30B-A3B-GGUF/Qwen3-30B-A3B-Q8_0.gguf"
LOCAL_MODEL_PATH_CONTAINER_DEFAULT="/root/.cache/huggingface/local/Qwen3-30B-A3B-GGUF/Qwen3-30B-A3B-Q8_0.gguf"
# vLLM GGUF：远程引用不能只写 repo_id。须为 <repo_id>/<file>.gguf 或 <repo_id>:<quant_type>（与 docker model 的 :UD-Q4_K_XL 同类）
GGUF_REPO=${GGUF_REPO:-unsloth/Qwen3-30B-A3B-GGUF}
GGUF_QUANT=${GGUF_QUANT:-BF16}
MODEL_NAME="${MODEL_NAME:-}"
# GGUF 仓库往往不含完整 HF tokenizer（vocab 等为 None），需单独指定同架构官方模型的 tokenizer
TOKENIZER=${TOKENIZER:-Qwen/Qwen3-30B-A3B}
PORT=${PORT:-8000}
# Qwen3-30B-A3B 原生约 32K，长上下文可配合 rope/YaRN 再调大
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
SERVE_MODEL_NAME=${SERVE_MODEL_NAME:-unsloth/Qwen3-30B-A3B-GGUF}
# vLLM 0.13+：CLI 仅有 --reasoning-parser（已无 --enable-reasoning）；Qwen3 文档旧示例需按版本调整
# 对 Qwen3 系列，qwen3 parser 与 enable_thinking 的配合更稳定；如需兼容旧方案可手动覆写为 deepseek_r1
ENABLE_REASONING=${ENABLE_REASONING:-1}
REASONING_PARSER=${REASONING_PARSER:-qwen3}
# 默认 auto 只认 safetensors/bin；Unsloth 仓库为 GGUF，必须 --load-format gguf，否则会报 Cannot find any model weights
EXTRA_ARGS=${EXTRA_ARGS:---load-format gguf --gpu-memory-utilization 0.85 --tensor-parallel-size 4}
CONTAINER_NAME=${CONTAINER_NAME:-models-api-vllm-qwen3-30b-a3b-gguf}
IMAGE_TAG=${IMAGE_TAG:-vllm/vllm-openai:latest}
SKIP_PULL=${SKIP_PULL:-1}
USE_RUNTIME_NVIDIA=${USE_RUNTIME_NVIDIA:-0}
HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}

usage() {
  echo "Usage: bash scripts/Qwen3-30B-A3B-GGUF/build_container.sh [options]"
  echo "Options:"
  echo "  --gpus <ids>     GPU IDs (default: 0,1,2,3,4,5,6,7)"
  echo "  --model <name>   模型路径或完整 GGUF 引用（默认优先本地 30B Q8_0，其次 \${GGUF_REPO}:\${GGUF_QUANT}）"
  echo "  --gguf-quant <t> 量化档，如 BF16（默认）/ UD-Q4_K_XL，会拼成 \${GGUF_REPO}:<t>"
  echo "  --tokenizer <id> HF tokenizer 仓库（默认: Qwen/Qwen3-30B-A3B，与 GGUF 同族）"
  echo "  --port <port>    Port number (default: 8000)"
  echo "  --extra '<args>' Extra vLLM args (default: --load-format gguf --gpu-memory-utilization 0.85 --tensor-parallel-size 4)"
  echo "  --pull           Pull vLLM image from network (default: skip pulling)"
  echo "  --skip-pull      Skip pulling vLLM image (default behavior)"
  echo "  --hf-endpoint <url> Hugging Face endpoint (default: https://hf-mirror.com, use empty to disable)"
  echo "  --no-reasoning   不传入 --reasoning-parser（不需要思维链解析时）"
  echo "  -h, --help       Show this help"
  echo ""
  echo "Env: MAX_MODEL_LEN, SERVE_MODEL_NAME, TOKENIZER, CONTAINER_NAME, IMAGE_TAG"
  echo "     GGUF_REPO, GGUF_QUANT, MODEL_NAME（若直接设 MODEL_NAME 则覆盖默认）"
  echo "     ENABLE_REASONING (默认 1), REASONING_PARSER (默认 qwen3，可覆写为 deepseek_r1)"
  echo "说明:"
  echo "  - vLLM 0.13：服务端使用 --reasoning-parser（无需再写 --enable-reasoning）；客户端 enable_thinking 等见文档；"
  echo "    对当前 Qwen3-30B-A3B-GGUF，默认 qwen3 parser 在 enable_thinking=true/false 下的 content/reasoning 字段更稳定；"
  echo "    enable_thinking=True 时仍可用提示词里的 /think、/no_think 做软切换。"
  echo "  - 权重为 GGUF：务必 --load-format gguf；位置参数须为 repo:量化档 或 repo/xxx.gguf（不能只写 repo）。"
  echo "  - GGUF 模型卡: https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF"
  echo "  - Qwen3 Instruct 行为说明: https://huggingface.co/Qwen/Qwen3-30B-A3B"
  echo ""
  echo "Examples:"
  echo "  bash scripts/Qwen3-30B-A3B-GGUF/build_container.sh"
  echo "  bash scripts/Qwen3-30B-A3B-GGUF/build_container.sh"
  echo "  MODEL_NAME=/root/.cache/huggingface/local/Qwen3-32B-GGUF/Qwen3-32B-Q8_0.gguf TOKENIZER=Qwen/Qwen3-32B SERVE_MODEL_NAME=local-qwen3-32b-q8 CONTAINER_NAME=models-api-vllm-qwen3-32b-q8 bash scripts/Qwen3-30B-A3B-GGUF/build_container.sh"
  echo "  GGUF_QUANT=BF16 bash scripts/Qwen3-30B-A3B-GGUF/build_container.sh"
  echo "  bash scripts/Qwen3-30B-A3B-GGUF/build_container.sh --gguf-quant UD-Q4_K_XL"
  echo "  REASONING_PARSER=deepseek_r1 bash scripts/Qwen3-30B-A3B-GGUF/build_container.sh"
  echo "  ENABLE_REASONING=0 bash scripts/Qwen3-30B-A3B-GGUF/build_container.sh   # 不传 reasoning-parser"
  echo "  bash scripts/Qwen3-30B-A3B-GGUF/build_container.sh --no-reasoning"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --gpus)
      GPU_IDS="$2"; shift 2;;
    --model)
      MODEL_NAME="$2"; shift 2;;
    --gguf-quant)
      GGUF_QUANT="$2"; shift 2;;
    --tokenizer)
      TOKENIZER="$2"; shift 2;;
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
    --no-reasoning)
      ENABLE_REASONING=0; shift 1;;
    -h|--help)
      usage; exit 0;;
    *)
      echo "Unknown option: $1"
      usage; exit 1;;
  esac
done

if [ -z "$MODEL_NAME" ]; then
  if [ -f "${LOCAL_MODEL_PATH_HOST_DEFAULT}" ]; then
    MODEL_NAME="${LOCAL_MODEL_PATH_CONTAINER_DEFAULT}"
  else
    MODEL_NAME="${GGUF_REPO}:${GGUF_QUANT}"
  fi
fi

if [ $SKIP_PULL -eq 0 ]; then
  echo "[+] Pulling image: ${IMAGE_TAG}"
  if ! docker pull "${IMAGE_TAG}"; then
    echo "[!] ERROR: Failed to pull image: ${IMAGE_TAG}"
    exit 1
  fi
fi

echo "[+] Stopping old container if exists: ${CONTAINER_NAME}"
docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

echo "[+] Running container with GPU ${GPU_IDS} on port ${PORT}, model: ${MODEL_NAME}, tokenizer: ${TOKENIZER}"

HAS_NVIDIA_RUNTIME=0
if docker info 2>/dev/null | grep -qE "Runtimes:.*nvidia"; then
    HAS_NVIDIA_RUNTIME=1
fi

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
    USE_RUNTIME_FLAG="--runtime=nvidia"
    USE_GPUS_FLAG=""
    echo "[+] Using nvidia runtime (auto-detected, recommended)"
else
    USE_RUNTIME_FLAG=""
    USE_GPUS_FLAG="--gpus all"
    echo "[+] Using --gpus all (auto-detected) with NVIDIA_VISIBLE_DEVICES=${GPU_IDS}"
fi

REASONING_FLAGS=""
if [ "${ENABLE_REASONING}" != "0" ]; then
  REASONING_FLAGS="--reasoning-parser ${REASONING_PARSER}"
  echo "[+] Reasoning parser enabled: ${REASONING_FLAGS}"
else
  echo "[!] --reasoning-parser omitted (ENABLE_REASONING=0); 思维链解析与 enable_thinking 相关能力可能不可用"
fi

# 模型 id 为位置参数；--tokenizer 解决 GGUF 侧 vocab 缺失（见 docker logs TypeError vocab_file None）
# 不再传 --trust-remote-code：vLLM 对 GGUF 路径会提示无 effect
VLLM_CMD="${MODEL_NAME} --tokenizer ${TOKENIZER} --served-model-name ${SERVE_MODEL_NAME} --host 0.0.0.0 --port 8000 --max-model-len ${MAX_MODEL_LEN} ${REASONING_FLAGS} ${EXTRA_ARGS}"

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
