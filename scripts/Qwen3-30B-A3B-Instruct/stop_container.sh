#!/bin/sh
set -e
cd "$(dirname "$0")/.."

# Stop container started by Qwen3-30B-A3B-Instruct/build_container.sh
CONTAINER_NAME=${CONTAINER_NAME:-models-api-vllm-qwen3-30b}

echo "[+] Stopping container: ${CONTAINER_NAME}"
if docker ps -q -f name="${CONTAINER_NAME}" | grep -q .; then
  docker stop "${CONTAINER_NAME}"
  echo "[+] Container stopped successfully"
else
  echo "[!] Container ${CONTAINER_NAME} is not running"
fi

# Also try docker-compose stop for completeness
docker compose down 2>/dev/null || true


