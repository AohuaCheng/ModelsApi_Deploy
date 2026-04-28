#!/bin/sh
set -e
cd "$(dirname "$0")/.."

CONTAINER_NAME=${CONTAINER_NAME:-models-api-vllm-qwen3-30b-a3b-gguf}

echo "[+] Stopping container: ${CONTAINER_NAME}"
if docker ps -q -f name="${CONTAINER_NAME}" | grep -q .; then
  docker stop "${CONTAINER_NAME}"
  echo "[+] Container stopped successfully"
else
  echo "[!] Container ${CONTAINER_NAME} is not running"
fi

docker compose down 2>/dev/null || true
