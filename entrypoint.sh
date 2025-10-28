#!/bin/sh
set -e

# Defaults already provided via Dockerfile ENV; allow overrides from the runtime env

if [ "${DEVICE:-cpu}" = "gpu" ]; then
  export VLLM_USE_VLLM_EXECUTOR=1
else
  export CUDA_VISIBLE_DEVICES=""
fi

exec python3 -m vllm.entrypoints.openai.api_server \
  --host "${HOST:-0.0.0.0}" \
  --port "${PORT:-8000}" \
  --model "${MODEL_NAME:-Qwen/Qwen2.5-0.5B-Instruct}" \
  --dtype "${DTYPE:-auto}" \
  --max-model-len "${MAX_MODEL_LEN:-4096}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE:-1}" \
  --served-model-name "${SERVE_MODEL_NAME:-local-model}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.7}" \
  ${EXTRA_ARGS:-}



