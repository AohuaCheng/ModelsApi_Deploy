# vLLM Token Generation Throughput Benchmark

用于测试 vLLM 部署模型的 token 生成吞吐量性能。

## 快速开始

### 完整性能测试（推荐）

```bash
cd /data2/cah/ModelsApi_Deploy/benchmarks

python3 token_throughput.py \
  --test-type both \
  --num-runs 10 \
  --num-requests 30 \
  --concurrency 15 \
  --output-length 512 \
  --output benchmark_full_test.json
```

### 快速测试

```bash
python3 token_throughput.py \
  --test-type both \
  --num-runs 5 \
  --num-requests 10 \
  --concurrency 5 \
  --output-length 256
```

## 对比不同 MAX_MODEL_LEN

```bash
# 测试 MAX_MODEL_LEN=4096
python3 token_throughput.py --output benchmark_4096.json

# 测试 MAX_MODEL_LEN=8192（修改配置后重启容器）
python3 token_throughput.py --output benchmark_8192.json
```

## 主要参数

- `--test-type`: 测试类型（`single`/`concurrent`/`both`，默认: `both`）
- `--num-runs`: 单请求测试运行次数（默认: 5）
- `--num-requests`: 并发测试请求数（默认: 10）
- `--concurrency`: 并发数（默认: 5）
- `--output-length`: 输出长度 `max_tokens`（默认: 512）
- `--output`: 结果文件名（可选，保存在 `results/` 目录）

## 输出指标

- **单请求测试**：平均延迟、P50/P95 延迟、平均 tokens/s
- **并发测试**：总吞吐量（tokens/s）、平均延迟、P50/P95/P99 延迟、成功率

结果自动保存到 `benchmarks/results/` 目录。

## 测试结果对比

**测试配置**（所有测试相同）：
- 测试类型：`both`（单请求 + 并发）
- 单请求测试运行次数：10
- 并发测试请求数：30
- 并发数：15
- 输出长度：512 tokens
- 硬件：8×RTX 3090（24GB/卡）

| 模型 | 量化方式 | MAX_MODEL_LEN | max-num-seqs | 单请求吞吐量 | 并发总吞吐量 | 平均延迟 | P95 延迟 |
|------|---------|---------------|--------------|------------|------------|---------|---------|
| Qwen3-30B-A3B-Instruct | FP16 | 4096 | - | 87.0 tok/s | 746.6 tok/s | 5.89s | 5.93s |
| Qwen3-30B-A3B-Instruct | FP16 | 8192 | - | 84.8 tok/s | 715.1 tok/s | 6.04s | 6.07s |
| Llama-3.3-70B-Instruct-AWQ | AWQ-Marlin | 1024 | 96 | 50.5 tok/s | 291.8 tok/s | 10.14s | 10.72s |
| Llama-3.3-70B-Instruct-AWQ | AWQ-Marlin | 2048 | 96 | 50.8 tok/s | 294.2 tok/s | 10.08s | 10.29s |


**结论**：
- **Qwen3-30B**: MAX_MODEL_LEN=4096 性能更优（+2.6% 单请求，+4.4% 并发）
- **Llama-3.3-70B-AWQ**: MAX_MODEL_LEN=2048 略优但差异 <1%，建议使用 1024 更安全
- **AWQ-Marlin 优化效果**：相比标准 AWQ，单请求 +224%，并发 +86%，功耗 -39%
- **模型对比**：Llama-3.3-70B 参数量是 Qwen3-30B 的 2.3 倍，吞吐量约为 58%（单请求）和 39%（并发）
