# Models API Deploy (vLLM)

使用 vLLM 部署本地 OpenAI 兼容的推理 API 服务。

## 快速开始

### Qwen2.5-7B-Instruct
```bash
bash scripts/Qwen2.5-7B-Instruct/build_container.sh
```

### Qwen3-30B-A3B-Instruct
```bash
bash scripts/Qwen3-30B-A3B-Instruct/build_container.sh
```

### Llama-3.3-70B-Instruct-AWQ
```bash
# 需要提供 Hugging Face token（Llama 是 gated model）
bash scripts/Llama-3.3-70B-Instruct-AWQ/build_container.sh --hf-token <YOUR_HF_TOKEN>
# 或设置环境变量
export HF_TOKEN=<YOUR_HF_TOKEN>
bash scripts/Llama-3.3-70B-Instruct-AWQ/build_container.sh
```

## 脚本位置

- **Qwen2.5-7B-Instruct**: `scripts/Qwen2.5-7B-Instruct/build_container.sh`
- **Qwen3-30B-A3B-Instruct**: `scripts/Qwen3-30B-A3B-Instruct/build_container.sh`
- **Llama-3.3-70B-Instruct-AWQ**: `scripts/Llama-3.3-70B-Instruct-AWQ/build_container.sh`
- **停止容器**: 各模型目录下的 `stop_container.sh`
- **修复 HF 缓存**: `scripts/fix_hf_cache.py`
- **客户端示例**: `client_example.py`

## 配置选项

各脚本支持的命令行参数请查看对应脚本的 `--help` 或源码。

常用参数：
- `--gpus <ids>`: 指定 GPU ID（如 `0,1,2,3`）
- `--model <name>`: 模型名称
- `--port <port>`: 服务端口（默认 8000）
- `--extra '<args>'`: 额外的 vLLM 参数
- `--hf-endpoint <url>`: Hugging Face 端点（默认使用镜像）
- `--hf-token <token>`: Hugging Face token（Llama 等 gated 模型必需）

## 验证服务

```bash
curl http://localhost:8000/v1/models
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "local-model", "messages": [{"role": "user", "content": "Hello!"}]}'
```

## 依赖

- Docker
- GPU 模式需要：NVIDIA Driver + `nvidia-container-toolkit`
