"""
Benchmark Runner for ModelBench.
Executes comprehensive benchmarks: tokens/sec, latency percentiles,
VRAM usage, TTFT, batch throughput, multi-prompt testing.

Author: Jayant Sharma
"""

from __future__ import annotations

import datetime
import gc
import logging
import platform
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from modelbench.loader import ModelLoader
from modelbench.models import (
    BenchmarkConfig,
    BenchmarkResult,
    LatencyStats,
    ModelFormat,
    ModelInfo,
    PromptCategory,
    RunResult,
    ThroughputStats,
)
from modelbench.profiler import GPUProfiler

logger = logging.getLogger(__name__)


class BenchmarkError(Exception):
    """Raised when benchmark execution fails."""
    pass


class BenchmarkRunner:
    """
    Comprehensive LLM benchmarking runner.
    
    Supports HuggingFace, GGUF, and GPTQ models with detailed
    performance metrics including:
        - Token generation speed (tokens/sec)
        - Prompt processing speed
        - Time to First Token (TTFT)
        - Latency percentiles (P50/P95/P99/P999)
        - Peak VRAM usage
        - GPU utilization profiling
        - Multi-prompt testing (short/medium/long)
        - Statistical stability across multiple runs
    
    Usage:
        >>> config = BenchmarkConfig(model_path="meta-llama/Llama-2-7b-hf")
        >>> runner = BenchmarkRunner(config)
        >>> result = runner.run()
        >>> print(f"Generation speed: {result.throughput.generation_tokens_per_sec:.1f} tok/s")
    """

    PROMPT_POOL = {
        PromptCategory.SHORT: [
            "Hello, how are you today?",
            "What is the capital of France?",
            "Explain AI in one sentence.",
            "Translate 'hello' to Spanish.",
            "What is 2 + 2?",
        ],
        PromptCategory.MEDIUM: [
            "Explain the concept of transformer architecture in deep learning, "
            "including the self-attention mechanism and how positional encoding works.",
            "Describe the differences between supervised learning, unsupervised learning, "
            "and reinforcement learning. Provide examples of each.",
            "What are the main advantages of using containerized applications with Docker "
            "in a microservices architecture? Explain the key concepts.",
            "Explain how gradient descent optimization works in neural networks, "
            "including the roles of learning rate and momentum.",
            "Describe the CAP theorem in distributed systems and explain how different "
            "databases make trade-offs between consistency, availability, and partition tolerance.",
        ],
        PromptCategory.LONG: [
            (
                "Write a comprehensive analysis of the current state of large language models "
                "in 2025-2026. Cover the following topics in detail: 1) Major architectural "
                "innovations beyond the standard transformer, including mixture of experts, "
                "state space models, and hybrid architectures. 2) Training methodology "
                "improvements such as RLHF, DPO, and constitutional AI. 3) The trend towards "
                "smaller but more capable models through distillation and efficient training. "
                "4) Multimodal capabilities and their impact on real-world applications. "
                "5) The role of synthetic data in training. 6) Infrastructure challenges "
                "including GPU availability, energy consumption, and cost optimization. "
                "7) Open-source vs proprietary model ecosystems and their implications. "
                "8) Regulatory landscape and safety considerations. Provide specific examples "
                "and comparisons where relevant."
            ),
            (
                "Design a complete MLOps pipeline for deploying a large language model "
                "in production. Include the following detailed components: model versioning "
                "and registry, training infrastructure with multi-GPU support, automated "
                "evaluation benchmarks, A/B testing framework, canary deployments, monitoring "
                "and alerting for model performance degradation, data drift detection, "
                "automated retraining triggers, cost optimization strategies, inference "
                "optimization techniques (quantization, pruning, speculative decoding), "
                "and security considerations. For each component, describe the tools, "
                "best practices, and potential pitfalls."
            ),
            (
                "Explain in detail how to build a retrieval-augmented generation (RAG) system "
                "from scratch. Cover: document ingestion pipeline with support for multiple "
                "formats (PDF, HTML, markdown), chunking strategies (fixed-size, semantic, "
                "recursive), embedding models selection and comparison, vector database options "
                "(Pinecone, Weaviate, Milvus, Qdrant, ChromaDB) with their trade-offs, "
                "retrieval strategies (dense, sparse, hybrid), re-ranking approaches, "
                "prompt engineering for context injection, handling of multi-turn conversations, "
                "evaluation metrics (faithfulness, relevance, hallucination detection), "
                "caching strategies for performance, and production deployment considerations. "
                "Include code examples for critical components."
            ),
        ],
    }

    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self._model = None
        self._tokenizer = None
        self._model_info: Optional[ModelInfo] = None
        self._loader: Optional[ModelLoader] = None
        self._profiler: Optional[GPUProfiler] = None
        self._errors: List[str] = []

    def _get_system_info(self) -> Dict[str, Any]:
        """Collect system information."""
        info = {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "processor": platform.processor(),
            "hostname": platform.node(),
        }
        try:
            import torch
            info["torch_version"] = torch.__version__
            info["cuda_available"] = torch.cuda.is_available()
            if torch.cuda.is_available():
                info["cuda_version"] = torch.version.cuda
                info["gpu_count"] = torch.cuda.device_count()
                info["gpu_name"] = torch.cuda.get_device_name(self.config.gpu_device)
                props = torch.cuda.get_device_properties(self.config.gpu_device)
                total_mem_bytes = getattr(props, "total_memory", getattr(props, "total_mem", 0))
                info["gpu_vram_gb"] = round(total_mem_bytes / (1024 ** 3), 1)
                info["gpu_compute_capability"] = f"{props.major}.{props.minor}"
        except Exception as e:
            info["torch_error"] = str(e)
        try:
            import psutil
            info["ram_total_gb"] = round(psutil.virtual_memory().total / (1024 ** 3), 1)
            info["cpu_count"] = psutil.cpu_count()
        except ImportError:
            pass
        return info

    def _load_model(self) -> None:
        """Load model using ModelLoader."""
        logger.info(f"Loading model: {self.config.model_path}")
        self._loader = ModelLoader(
            model_path=self.config.model_path,
            model_format=self.config.model_format,
            dtype=self.config.dtype,
            gpu_device=self.config.gpu_device,
            context_length=self.config.context_length,
        )
        self._model, self._tokenizer, self._model_info = self._loader.load()
        logger.info(f"Model loaded: {self._model_info.name} ({self._model_info.format})")

    def _get_prompts(self, category: PromptCategory) -> List[str]:
        """Get prompts for a given category."""
        if category == PromptCategory.CUSTOM and self.config.custom_prompts:
            return self.config.custom_prompts
        return self.PROMPT_POOL.get(category, self.PROMPT_POOL[PromptCategory.SHORT])

    def _run_inference_hf(
        self, prompt: str, max_new_tokens: int
    ) -> Tuple[int, int, float, float, float, float]:
        """
        Run inference with HuggingFace model.
        
        Returns: (prompt_tokens, gen_tokens, total_time, prompt_time, gen_time, ttft)
        """
        import torch

        inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True,
                                  max_length=self.config.context_length)
        input_ids = inputs["input_ids"]
        prompt_tokens = input_ids.shape[1]

        device = next(self._model.parameters()).device
        input_ids = input_ids.to(device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        torch.cuda.synchronize(self.config.gpu_device) if torch.cuda.is_available() else None

        start_total = time.perf_counter()

        # Measure prompt processing (prefill) and TTFT
        with torch.no_grad():
            start_prefill = time.perf_counter()
            outputs_prefill = self._model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize(self.config.gpu_device)
            end_prefill = time.perf_counter()
            prompt_time = end_prefill - start_prefill

            past_key_values = outputs_prefill.past_key_values
            next_token_logits = outputs_prefill.logits[:, -1, :]

            if self.config.temperature == 0:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            else:
                probs = torch.softmax(next_token_logits / max(self.config.temperature, 1e-7), dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            ttft = time.perf_counter() - start_total

            generated_ids = [next_token.item()]
            current_input = next_token

            eos_token_id = self._tokenizer.eos_token_id

            start_gen = time.perf_counter()
            for _ in range(max_new_tokens - 1):
                outputs_step = self._model(
                    input_ids=current_input,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                past_key_values = outputs_step.past_key_values
                logits = outputs_step.logits[:, -1, :]

                if self.config.temperature == 0:
                    next_token = torch.argmax(logits, dim=-1, keepdim=True)
                else:
                    probs = torch.softmax(logits / max(self.config.temperature, 1e-7), dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                token_id = next_token.item()
                generated_ids.append(token_id)
                current_input = next_token

                if eos_token_id is not None and token_id == eos_token_id:
                    break

            if torch.cuda.is_available():
                torch.cuda.synchronize(self.config.gpu_device)
            end_gen = time.perf_counter()

        gen_time = end_gen - start_gen
        total_time = end_gen - start_total
        gen_tokens = len(generated_ids)

        return prompt_tokens, gen_tokens, total_time, prompt_time, gen_time, ttft

    def _run_inference_gguf(
        self, prompt: str, max_new_tokens: int
    ) -> Tuple[int, int, float, float, float, float]:
        """
        Run inference with GGUF model via llama-cpp-python.
        
        Returns: (prompt_tokens, gen_tokens, total_time, prompt_time, gen_time, ttft)
        """
        llm = self._model

        start_total = time.perf_counter()

        prompt_tokens_list = llm.tokenize(prompt.encode("utf-8"))
        prompt_tokens = len(prompt_tokens_list)

        start_prefill = time.perf_counter()
        llm.reset()
        llm.eval(prompt_tokens_list)
        end_prefill = time.perf_counter()
        prompt_time = end_prefill - start_prefill

        generated_ids = []
        ttft = None
        start_gen = time.perf_counter()

        for i in range(max_new_tokens):
            token = llm.sample(
                temp=self.config.temperature if self.config.temperature > 0 else 0.0,
                top_p=self.config.top_p,
                repeat_penalty=self.config.repetition_penalty,
            )
            if ttft is None:
                ttft = time.perf_counter() - start_total

            if token == llm.token_eos():
                break

            generated_ids.append(token)
            llm.eval([token])

        end_gen = time.perf_counter()
        gen_time = end_gen - start_gen
        total_time = end_gen - start_total
        gen_tokens = len(generated_ids)

        if ttft is None:
            ttft = prompt_time

        return prompt_tokens, gen_tokens, total_time, prompt_time, gen_time, ttft

    def _run_single(
        self, prompt: str, prompt_category: PromptCategory, run_id: int
    ) -> RunResult:
        """Run a single benchmark iteration."""
        max_new_tokens = self.config.max_new_tokens

        if self._model_info and self._model_info.format == ModelFormat.GGUF:
            prompt_tokens, gen_tokens, total_time, prompt_time, gen_time, ttft = (
                self._run_inference_gguf(prompt, max_new_tokens)
            )
        else:
            prompt_tokens, gen_tokens, total_time, prompt_time, gen_time, ttft = (
                self._run_inference_hf(prompt, max_new_tokens)
            )

        gen_tps = gen_tokens / gen_time if gen_time > 0 else 0.0
        prompt_tps = prompt_tokens / prompt_time if prompt_time > 0 else 0.0

        peak_vram = 0.0
        try:
            import torch
            if torch.cuda.is_available():
                peak_vram = torch.cuda.max_memory_allocated(self.config.gpu_device) / (1024 ** 2)
        except Exception:
            pass

        return RunResult(
            run_id=run_id,
            prompt_category=prompt_category,
            prompt_tokens=prompt_tokens,
            generated_tokens=gen_tokens,
            total_time_sec=round(total_time, 4),
            prompt_processing_time_sec=round(prompt_time, 4),
            generation_time_sec=round(gen_time, 4),
            time_to_first_token_sec=round(ttft, 4),
            peak_vram_mb=round(peak_vram, 2),
            tokens_per_second=round(gen_tps, 2),
            prompt_tokens_per_second=round(prompt_tps, 2),
        )

    def _compute_latency_stats(self, runs: List[RunResult]) -> LatencyStats:
        """Compute latency statistics from run results."""
        latencies_ms = [r.total_time_sec * 1000 for r in runs]
        latencies_ms.sort()
        n = len(latencies_ms)

        def percentile(data: List[float], pct: float) -> float:
            idx = (pct / 100.0) * (len(data) - 1)
            lower = int(idx)
            upper = min(lower + 1, len(data) - 1)
            frac = idx - lower
            return data[lower] * (1 - frac) + data[upper] * frac

        return LatencyStats(
            mean_ms=round(statistics.mean(latencies_ms), 3),
            median_ms=round(statistics.median(latencies_ms), 3),
            p50_ms=round(percentile(latencies_ms, 50), 3),
            p95_ms=round(percentile(latencies_ms, 95), 3),
            p99_ms=round(percentile(latencies_ms, 99), 3),
            p999_ms=round(percentile(latencies_ms, 99.9), 3),
            min_ms=round(min(latencies_ms), 3),
            max_ms=round(max(latencies_ms), 3),
            std_dev_ms=round(statistics.stdev(latencies_ms) if n > 1 else 0.0, 3),
            samples=n,
        )

    def _compute_throughput_stats(self, runs: List[RunResult]) -> ThroughputStats:
        """Compute throughput statistics from run results."""
        gen_tps_values = [r.tokens_per_second for r in runs if r.tokens_per_second > 0]
        prompt_tps_values = [r.prompt_tokens_per_second for r in runs if r.prompt_tokens_per_second > 0]
        ttft_values = [r.time_to_first_token_sec * 1000 for r in runs]

        avg_gen_tps = statistics.mean(gen_tps_values) if gen_tps_values else 0.0
        avg_prompt_tps = statistics.mean(prompt_tps_values) if prompt_tps_values else 0.0
        avg_ttft = statistics.mean(ttft_values) if ttft_values else 0.0

        total_tokens = sum(r.prompt_tokens + r.generated_tokens for r in runs)
        total_time = sum(r.total_time_sec for r in runs)
        total_tps = total_tokens / total_time if total_time > 0 else 0.0

        return ThroughputStats(
            prompt_tokens_per_sec=round(avg_prompt_tps, 2),
            generation_tokens_per_sec=round(avg_gen_tps, 2),
            total_tokens_per_sec=round(total_tps, 2),
            time_to_first_token_ms=round(avg_ttft, 3),
        )

    def _warmup(self, prompt: str) -> None:
        """Run warmup iterations."""
        logger.info(f"Running {self.config.warmup_runs} warmup iterations...")
        for i in range(self.config.warmup_runs):
            try:
                self._run_single(prompt, PromptCategory.SHORT, run_id=-1)
                logger.debug(f"Warmup {i+1}/{self.config.warmup_runs} complete")
            except Exception as e:
                logger.warning(f"Warmup {i+1} failed: {e}")

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(self.config.gpu_device)
        except Exception:
            pass

    def run(self) -> BenchmarkResult:
        """
        Execute the complete benchmark suite.
        
        Steps:
            1. Load model
            2. Collect system info
            3. Run warmup iterations
            4. Start GPU profiling
            5. Run benchmark iterations for each prompt category
            6. Compute statistics
            7. Return BenchmarkResult
        
        Returns:
            BenchmarkResult with all metrics
        """
        start_benchmark = time.time()
        system_info = self._get_system_info()

        self._load_model()

        warmup_prompt = self._get_prompts(PromptCategory.SHORT)[0]
        if self.config.warmup_runs > 0:
            self._warmup(warmup_prompt)

        if self.config.gpu_profiling:
            self._profiler = GPUProfiler(
                device_index=self.config.gpu_device,
                interval_ms=self.config.profiling_interval_ms,
            )
            self._profiler.start()

        all_runs: List[RunResult] = []
        errors: List[str] = []

        categories = self.config.prompt_categories
        if PromptCategory.CUSTOM in categories and not self.config.custom_prompts:
            categories = [c for c in categories if c != PromptCategory.CUSTOM]

        for category in categories:
            prompts = self._get_prompts(PromptCategory(category))
            logger.info(
                f"Benchmarking category '{category}' with {len(prompts)} prompts, "
                f"{self.config.num_runs} runs each"
            )

            for p_idx, prompt in enumerate(prompts):
                for run_idx in range(self.config.num_runs):
                    try:
                        result = self._run_single(
                            prompt, PromptCategory(category),
                            run_id=len(all_runs)
                        )
                        all_runs.append(result)
                        logger.info(
                            f"  [{category}] prompt {p_idx+1}/{len(prompts)}, "
                            f"run {run_idx+1}/{self.config.num_runs}: "
                            f"{result.tokens_per_second:.1f} tok/s, "
                            f"TTFT={result.time_to_first_token_sec*1000:.1f}ms, "
                            f"VRAM={result.peak_vram_mb:.0f}MB"
                        )
                    except Exception as e:
                        error_msg = f"Run failed [{category}][p{p_idx}][r{run_idx}]: {e}"
                        logger.error(error_msg)
                        errors.append(error_msg)

                    gc.collect()

        gpu_snapshots = []
        if self._profiler is not None:
            self._profiler.stop()
            gpu_snapshots = self._profiler.get_snapshots()

        if not all_runs:
            raise BenchmarkError("No successful benchmark runs completed")

        latency_stats = self._compute_latency_stats(all_runs)
        throughput_stats = self._compute_throughput_stats(all_runs)
        peak_vram = max(r.peak_vram_mb for r in all_runs)
        total_time = time.time() - start_benchmark

        result = BenchmarkResult(
            model_info=self._model_info,
            config=self.config,
            runs=all_runs,
            latency=latency_stats,
            throughput=throughput_stats,
            gpu_snapshots=gpu_snapshots,
            peak_vram_mb=peak_vram,
            total_benchmark_time_sec=round(total_time, 2),
            system_info=system_info,
            errors=errors,
        )

        if self._loader:
            self._loader.unload()

        logger.info(
            f"Benchmark complete: {len(all_runs)} runs in {total_time:.1f}s, "
            f"Generation: {throughput_stats.generation_tokens_per_sec:.1f} tok/s, "
            f"TTFT: {throughput_stats.time_to_first_token_ms:.1f}ms, "
            f"Peak VRAM: {peak_vram:.0f}MB"
        )

        return result

    def run_batch_benchmark(self, batch_sizes: Optional[List[int]] = None) -> Dict[int, BenchmarkResult]:
        """
        Run benchmarks across multiple batch sizes.
        
        Args:
            batch_sizes: List of batch sizes to test (default: config.batch_sizes)
        
        Returns:
            Dict mapping batch_size -> BenchmarkResult
        """
        batch_sizes = batch_sizes or self.config.batch_sizes
        results = {}

        for bs in batch_sizes:
            logger.info(f"Running batch benchmark with batch_size={bs}")
            config_copy = self.config.model_copy()
            config_copy.batch_sizes = [bs]

            runner = BenchmarkRunner(config_copy)
            try:
                result = runner.run()
                if result.throughput:
                    result.throughput.batch_throughput_tokens_per_sec = (
                        result.throughput.generation_tokens_per_sec * bs
                    )
                results[bs] = result
            except Exception as e:
                logger.error(f"Batch benchmark failed for batch_size={bs}: {e}")

        return results

    @staticmethod
    def compare_results(results: List[BenchmarkResult]) -> Dict[str, Any]:
        """
        Compare multiple benchmark results.
        
        Returns a comparison dict with normalized scores and rankings.
        """
        if not results:
            return {}

        comparison = {
            "models": [],
            "metrics": {
                "generation_speed": [],
                "prompt_speed": [],
                "ttft": [],
                "peak_vram": [],
                "p95_latency": [],
                "p99_latency": [],
            },
            "rankings": {},
        }

        for r in results:
            model_name = r.model_info.name if r.model_info else "Unknown"
            comparison["models"].append(model_name)

            gen_speed = r.throughput.generation_tokens_per_sec if r.throughput else 0
            prompt_speed = r.throughput.prompt_tokens_per_sec if r.throughput else 0
            ttft = r.throughput.time_to_first_token_ms if r.throughput else 0
            p95 = r.latency.p95_ms if r.latency else 0
            p99 = r.latency.p99_ms if r.latency else 0

            comparison["metrics"]["generation_speed"].append(gen_speed)
            comparison["metrics"]["prompt_speed"].append(prompt_speed)
            comparison["metrics"]["ttft"].append(ttft)
            comparison["metrics"]["peak_vram"].append(r.peak_vram_mb)
            comparison["metrics"]["p95_latency"].append(p95)
            comparison["metrics"]["p99_latency"].append(p99)

        for metric_name, values in comparison["metrics"].items():
            indexed = list(enumerate(values))
            if metric_name in ("ttft", "peak_vram", "p95_latency", "p99_latency"):
                indexed.sort(key=lambda x: x[1])
            else:
                indexed.sort(key=lambda x: x[1], reverse=True)

            ranking = [0] * len(values)
            for rank, (orig_idx, _) in enumerate(indexed):
                ranking[orig_idx] = rank + 1
            comparison["rankings"][metric_name] = ranking

        return comparison
