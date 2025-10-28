FROM vllm/vllm-openai:latest

# Environment defaults (can be overridden by docker-compose or env file)
ENV HOST=0.0.0.0 \
    PORT=8000 \
    MODEL_NAME=Qwen/Qwen2.5-0.5B-Instruct \
    DTYPE=auto \
    DEVICE=cpu \
    MAX_MODEL_LEN=4096 \
    TENSOR_PARALLEL_SIZE=1 \
    SERVE_MODEL_NAME=local-model \
    EXTRA_ARGS=

# Copy entrypoint
COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

EXPOSE 8000
ENTRYPOINT ["/app/entrypoint.sh"]


