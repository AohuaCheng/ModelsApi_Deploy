## Models API Deploy (vLLM)

This folder provides a ready-to-run setup to deploy a local OpenAI-compatible inference API powered by vLLM. It runs via simple shell scripts (no docker-compose required) and supports both GPU and CPU modes.

### Features
- Single script to build and run the container
- Defaults tuned for low VRAM usage (Qwen 0.5B, gpu-memory-utilization 0.3)
- Works with bash or sh
- Example Python client using the OpenAI SDK

### Prerequisites
- Docker
- For GPU: NVIDIA Driver + `nvidia-container-toolkit`
- Ensure your user can access Docker without sudo (optional):
  - `sudo usermod -aG docker $USER && newgrp docker`

### Configuration
Defaults are provided via environment variables inside the image and scripts. You can also use a `.env` if desired.

```
MODEL_NAME=Qwen/Qwen2.5-0.5B-Instruct
HOST=0.0.0.0
PORT=8000
DTYPE=auto
DEVICE=gpu
MAX_MODEL_LEN=2048
TENSOR_PARALLEL_SIZE=1
SERVE_MODEL_NAME=local-model
GPU_MEMORY_UTILIZATION=0.3
EXTRA_ARGS=
```

For GPU, change `DEVICE=gpu` and select a suitable model (e.g. `TinyLlama/TinyLlama-1.1B-Chat-v1.0` or larger).

### Start (defaults: GPU 0, Qwen 0.5B, 0.3 mem util)
Run with bash or sh:
```
sh scripts/build_container.sh
# or
bash scripts/build_container.sh
```
API will be available at `http://localhost:8000/v1`.

### Useful variants
Select specific GPUs, CPU mode, or a different model:
```
bash scripts/build_container.sh --gpus 0,1
bash scripts/build_container.sh --cpu
bash scripts/build_container.sh --model Qwen/Qwen2.5-7B-Instruct
```
To further reduce VRAM usage:
```
bash scripts/build_container.sh --extra "--gpu-memory-utilization 0.2 --max-model-len 1024"
```

### Stop
Stop the running container (works with bash or sh):
```
sh scripts/stop.sh
```

### Verify with curl
```
curl -X GET http://localhost:8000/health
curl -X GET http://localhost:8000/v1/models
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local-model",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 64
  }'
```

### Test with Python client
Create a venv, install `openai`, and run the example:
```
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip openai
python client_example.py
```

You should see a model response printed. The client connects to `http://localhost:8000/v1` and uses `api_key="dummy"`.

### Notes
- CPU mode is best for tiny models and functional testing. For real workloads, use GPU.
- The service is OpenAI-compatible; point SDKs at `http://localhost:8000/v1`.
- To persist HF cache across runs, a local volume is mounted at `~/.cache/huggingface`.

# ModelsApi_Deploy
Deploy local model api containers 
