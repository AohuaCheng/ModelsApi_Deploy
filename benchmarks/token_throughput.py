#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vLLM Token Generation Throughput Benchmark

测试不同 MAX_MODEL_LEN 配置下的 token 生成吞吐量：
- 单请求延迟和吞吐量
- 并发请求的总吞吐量
- 不同输入长度的影响
"""

import os
import sys
import time
import json
import asyncio
import argparse
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests


@dataclass
class BenchmarkResult:
    """单次请求的测试结果"""
    request_id: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency: float  # 总延迟（秒）
    tokens_per_second: float  # tokens/second
    success: bool = True
    time_to_first_token: Optional[float] = None  # 首token延迟（秒）
    error: Optional[str] = None


@dataclass
class BenchmarkSummary:
    """测试汇总结果"""
    model_name: str
    max_model_len: Optional[int]
    test_type: str  # "single" or "concurrent"
    num_requests: int
    concurrency: int
    avg_input_tokens: float
    avg_output_tokens: float
    avg_latency: float
    avg_tokens_per_second: float
    total_tokens_per_second: float  # 总吞吐量
    p50_latency: float
    p95_latency: float
    p99_latency: float
    success_rate: float
    timestamp: str


class VLLMBenchmark:
    def __init__(
        self,
        api_url: str = "http://localhost:8000/v1/chat/completions",
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.0,
    ):
        self.api_url = api_url
        self.api_key = api_key
        self.temperature = temperature
        self.headers = {
            "Content-Type": "application/json",
        }
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        
        # 如果没有指定模型名称，自动检测第一个可用模型
        if model_name is None:
            self.model_name = self._detect_available_model()
        else:
            self.model_name = model_name
    
    def _detect_available_model(self) -> str:
        """自动检测可用的模型名称"""
        try:
            models_url = self.api_url.replace("/v1/chat/completions", "/v1/models")
            response = requests.get(models_url, headers=self.headers, timeout=10)
            if response.status_code == 200:
                data = response.json()
                if data.get("data") and len(data["data"]) > 0:
                    model_id = data["data"][0]["id"]
                    print(f"✓ 自动检测到模型: {model_id}")
                    return model_id
            raise ValueError("无法获取模型列表")
        except Exception as e:
            print(f"⚠ 警告: 无法自动检测模型 ({e})")
            print("请使用 --model 参数指定模型名称")
            # 返回一些常见的默认值
            return "local-qwen3-30b"

    def _make_request(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 512,
        request_id: int = 0,
    ) -> BenchmarkResult:
        """发送单个请求并记录性能指标"""
        start_time = time.time()
        
        try:
            payload = {
                "model": self.model_name,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": self.temperature,
                "stream": False,
                # 对 Qwen3 系列，吞吐基准默认关闭 thinking，避免额外推理链影响统计一致性
                "chat_template_kwargs": {"enable_thinking": False},
            }
            
            response = requests.post(
                self.api_url,
                headers=self.headers,
                json=payload,
                timeout=300,
            )
            
            end_time = time.time()
            latency = end_time - start_time
            
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
            
            data = response.json()
            usage = data.get("usage", {})
            input_tokens = usage.get("prompt_tokens", 0)
            output_tokens = usage.get("completion_tokens", 0)
            total_tokens = usage.get("total_tokens", 0)
            
            tokens_per_second = output_tokens / latency if latency > 0 else 0
            
            return BenchmarkResult(
                request_id=request_id,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                latency=latency,
                tokens_per_second=tokens_per_second,
                success=True,
            )
        except Exception as e:
            end_time = time.time()
            latency = end_time - start_time
            return BenchmarkResult(
                request_id=request_id,
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
                latency=latency,
                tokens_per_second=0,
                success=False,
                error=str(e),
            )

    def test_single_request(
        self,
        input_length: int = 100,
        output_length: int = 512,
        num_runs: int = 5,
    ) -> BenchmarkSummary:
        """测试单请求性能（多次运行取平均）"""
        print(f"\n单请求性能测试 (运行 {num_runs} 次, 输出 {output_length} tokens)")
        
        # 生成测试消息
        messages = [
            {
                "role": "user",
                "content": "请详细解释一下" + "人工智能" * (input_length // 10) + "。"
            }
        ]
        
        results: List[BenchmarkResult] = []
        
        for i in range(num_runs):
            print(f"  [{i+1}/{num_runs}]", end=" ", flush=True)
            result = self._make_request(
                messages=messages,
                max_tokens=output_length,
                request_id=i,
            )
            results.append(result)
            if result.success:
                print(f"✓ {result.tokens_per_second:.1f} tok/s ({result.latency:.2f}s)")
            else:
                print(f"✗ {result.error[:50]}")
            time.sleep(0.5)  # 短暂延迟避免过载
        
        return self._calculate_summary(results, "single", 1)

    def test_concurrent_requests(
        self,
        num_requests: int = 10,
        concurrency: int = 5,
        input_length: int = 100,
        output_length: int = 512,
    ) -> BenchmarkSummary:
        """测试并发请求性能"""
        print(f"\n并发性能测试 ({num_requests} 请求, {concurrency} 并发, {output_length} tokens)")
        
        messages = [
            {
                "role": "user",
                "content": "请详细解释一下" + "机器学习" * (input_length // 10) + "。"
            }
        ]
        
        results: List[BenchmarkResult] = []
        start_time = time.time()
        completed = 0
        
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [
                executor.submit(
                    self._make_request,
                    messages=messages,
                    max_tokens=output_length,
                    request_id=i,
                )
                for i in range(num_requests)
            ]
            
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                completed += 1
                if result.success:
                    print(f"  [{completed}/{num_requests}] ✓ {result.tokens_per_second:.1f} tok/s")
                else:
                    print(f"  [{completed}/{num_requests}] ✗ {result.error[:50]}")
        
        total_time = time.time() - start_time
        
        summary = self._calculate_summary(results, "concurrent", concurrency, total_time)
        summary.avg_latency = total_time / num_requests  # 实际平均延迟
        
        return summary

    def _calculate_summary(
        self,
        results: List[BenchmarkResult],
        test_type: str,
        concurrency: int,
        total_wall_time: Optional[float] = None,
    ) -> BenchmarkSummary:
        """计算汇总统计"""
        successful_results = [r for r in results if r.success]
        
        if not successful_results:
            raise ValueError("所有请求都失败了！")
        
        latencies = [r.latency for r in successful_results]
        latencies.sort()
        
        n = len(latencies)
        p50_idx = int(n * 0.5)
        p95_idx = int(n * 0.95)
        p99_idx = int(n * 0.99)
        
        total_output_tokens = sum(r.output_tokens for r in successful_results)
        
        # 对于并发测试，使用实际总时间；对于单请求测试，使用延迟总和
        if test_type == "concurrent" and total_wall_time is not None:
            total_time = total_wall_time
        else:
            total_time = sum(r.latency for r in successful_results)
        
        return BenchmarkSummary(
            model_name=self.model_name,
            max_model_len=None,  # 需要从环境变量或API获取
            test_type=test_type,
            num_requests=len(results),
            concurrency=concurrency,
            avg_input_tokens=sum(r.input_tokens for r in successful_results) / len(successful_results),
            avg_output_tokens=sum(r.output_tokens for r in successful_results) / len(successful_results),
            avg_latency=sum(r.latency for r in successful_results) / len(successful_results),
            avg_tokens_per_second=sum(r.tokens_per_second for r in successful_results) / len(successful_results),
            total_tokens_per_second=total_output_tokens / total_time if total_time > 0 else 0,
            p50_latency=latencies[p50_idx] if p50_idx < n else latencies[-1],
            p95_latency=latencies[p95_idx] if p95_idx < n else latencies[-1],
            p99_latency=latencies[p99_idx] if p99_idx < n else latencies[-1],
            success_rate=len(successful_results) / len(results),
            timestamp=datetime.now().isoformat(),
        )

    def print_summary(self, summary: BenchmarkSummary):
        """打印测试结果摘要"""
        print(f"\n{'─'*60}")
        print(f"结果摘要 ({summary.test_type})")
        print(f"{'─'*60}")
        print(f"  成功率: {summary.success_rate*100:.1f}%")
        print(f"  平均延迟: {summary.avg_latency:.2f}s (P50: {summary.p50_latency:.2f}s, P95: {summary.p95_latency:.2f}s)")
        print(f"  平均吞吐量: {summary.avg_tokens_per_second:.1f} tok/s")
        if summary.test_type == "concurrent":
            print(f"  总吞吐量: {summary.total_tokens_per_second:.1f} tok/s")
        print(f"{'─'*60}")


def main():
    parser = argparse.ArgumentParser(description="vLLM Token Generation Throughput Benchmark")
    parser.add_argument(
        "--api-url",
        type=str,
        default="http://localhost:8000/v1/chat/completions",
        help="vLLM API URL",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name (default: auto-detect from API)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0).",
    )
    parser.add_argument(
        "--test-type",
        type=str,
        choices=["single", "concurrent", "both"],
        default="both",
        help="Test type: single, concurrent, or both",
    )
    parser.add_argument(
        "--num-requests",
        type=int,
        default=10,
        help="Number of requests for concurrent test",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=5,
        help="Concurrency level",
    )
    parser.add_argument(
        "--input-length",
        type=int,
        default=100,
        help="Approximate input length in tokens",
    )
    parser.add_argument(
        "--output-length",
        type=int,
        default=512,
        help="Output length (max_tokens)",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=5,
        help="Number of runs for single request test",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file path",
    )
    
    args = parser.parse_args()
    
    benchmark = VLLMBenchmark(
        api_url=args.api_url,
        model_name=args.model,
        temperature=args.temperature,
    )
    
    results = []
    
    if args.test_type in ["single", "both"]:
        single_summary = benchmark.test_single_request(
            input_length=args.input_length,
            output_length=args.output_length,
            num_runs=args.num_runs,
        )
        benchmark.print_summary(single_summary)
        results.append(asdict(single_summary))
    
    if args.test_type in ["concurrent", "both"]:
        concurrent_summary = benchmark.test_concurrent_requests(
            num_requests=args.num_requests,
            concurrency=args.concurrency,
            input_length=args.input_length,
            output_length=args.output_length,
        )
        benchmark.print_summary(concurrent_summary)
        results.append(asdict(concurrent_summary))
    
    # 保存结果到 benchmarks/results 目录
    results_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(results_dir, exist_ok=True)
    
    if args.output:
        output_path = args.output
        if not os.path.isabs(output_path):
            output_path = os.path.join(results_dir, output_path)
    else:
        output_path = os.path.join(
            results_dir,
            f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n✓ 结果已保存: {output_path}")


if __name__ == "__main__":
    main()

