## Models API Deploy (vLLM)

This folder provides a ready-to-run setup to deploy a local OpenAI-compatible inference API powered by vLLM. It runs via simple shell scripts (no docker-compose required) and supports both GPU and CPU modes.

### Features
- Single script to build and run the container
- Defaults: Qwen 7B model, GPU memory utilization 0.85
- Auto-detects and uses NVIDIA runtime for GPU support
- Defaults to skip Docker image pulling (uses local image or loads from file)
- Defaults to use Hugging Face mirror for faster model downloads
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
MODEL_NAME=Qwen/Qwen2.5-7B-Instruct
HOST=0.0.0.0
PORT=8000
DTYPE=auto
DEVICE=gpu
MAX_MODEL_LEN=2048
TENSOR_PARALLEL_SIZE=1
SERVE_MODEL_NAME=local-model
GPU_MEMORY_UTILIZATION=0.85
EXTRA_ARGS=
HF_ENDPOINT=https://hf-mirror.com  # Hugging Face mirror (default)
```

**Default Behavior:**
- Skips Docker image pulling (uses local image or loads from `vllm-base-image.tar` if available)
- Uses Hugging Face mirror (`https://hf-mirror.com`) for faster model downloads
- Auto-detects NVIDIA runtime for GPU support

For GPU, change `DEVICE=gpu` and select a suitable model (e.g. `Qwen/Qwen2.5-7B-Instruct` or larger).

### Start (defaults: GPU 0, Qwen 7B, 0.85 mem util)
Run with bash or sh:
```
sh scripts/build_container.sh
# or
bash scripts/build_container.sh
```
API will be available at `http://localhost:8000/v1`.

**Default behavior:**
- Uses local Docker image (skips pulling from network)
- Uses Hugging Face mirror for model downloads
- Auto-detects GPU runtime

### Useful variants

**Select specific GPUs, CPU mode, or different model:**
```
bash scripts/build_container.sh --gpus 0,1
bash scripts/build_container.sh --cpu
bash scripts/build_container.sh --model Qwen/Qwen2.5-0.5B-Instruct
```

**Pull Docker image from network (if local image not available):**
```
bash scripts/build_container.sh --pull
```

**Use official Hugging Face (disable mirror):**
```
bash scripts/build_container.sh --hf-endpoint ''
```

**Use custom Hugging Face endpoint:**
```
bash scripts/build_container.sh --hf-endpoint https://your-mirror.com
```

**Reduce VRAM usage:**
```
bash scripts/build_container.sh --extra "--gpu-memory-utilization 0.3 --max-model-len 1024"
```

**All available options:**
```
--gpus <ids>          GPU IDs (default: 0)
--model <name>        Model name (default: Qwen/Qwen2.5-7B-Instruct)
--port <port>         Port number (default: 8000)
--extra '<args>'      Extra vLLM arguments
--pull                Pull base image from network (default: skip)
--skip-pull           Skip pulling base image (default behavior)
--hf-endpoint <url>   Hugging Face endpoint (default: https://hf-mirror.com)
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
- **Image Management**: By default, the script skips pulling Docker images. If you need to update the base image, use `--pull` flag or manually pull: `docker pull vllm/vllm-openai:latest`
- **Model Downloads**: Defaults to using Hugging Face mirror (`https://hf-mirror.com`) for faster downloads. Use `--hf-endpoint ''` to use official source.
- **GPU Support**: Automatically detects and uses NVIDIA runtime. GPU access is configured via `--gpus` flag and `DEVICE=gpu` environment variable.
- **CPU Mode**: Best for tiny models and functional testing. For real workloads, use GPU.
- **OpenAI Compatibility**: The service is OpenAI-compatible; point SDKs at `http://localhost:8000/v1`.
- **Cache Persistence**: HF cache is persisted across runs via mounted volume at `~/.cache/huggingface`.

# ModelsApi_Deploy
Deploy local model api containers 
