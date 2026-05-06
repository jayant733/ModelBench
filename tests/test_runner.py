"""
Tests for ModelBench runner module.

Author: Jayant Sharma
"""

import json
import time
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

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
from modelbench.runner import BenchmarkRunner, BenchmarkError


class TestBenchmarkConfig:
    """Tests for BenchmarkConfig model."""

    def test_default_config(self):
        config = BenchmarkConfig(model_path="test-model")
        assert config.model_path == "test-model"
        assert config.max_new_tokens == 128
        assert config.num_runs == 5
        assert config.warmup_runs == 2
        assert config.gpu_device == 0
        assert config.dtype == "auto"
        assert config.temperature == 0.0
        assert config.gpu_profiling is True

    def test_custom_config(self):
        config = BenchmarkConfig(
            model_path="/path/to/model.gguf",
            model_format=ModelFormat.GGUF,
            max_new_tokens=256,
            num_runs=10,
            warmup_runs=3,
            gpu_device=1,
            dtype="float16",
            temperature=0.7,
            top_p=0.9,
        )
        assert config.model_format == "gguf"
        assert config.max_new_tokens == 256
        assert config.num_runs == 10
        assert config.dtype == "float16"
        assert config.temperature == 0.7

    def test_invalid_dtype(self):
        with pytest.raises(ValueError):
            BenchmarkConfig(model_path="test", dtype="invalid_type")

    def test_prompt_categories_default(self):
        config = BenchmarkConfig(model_path="test")
        assert PromptCategory.SHORT in config.prompt_categories
        assert PromptCategory.MEDIUM in config.prompt_categories
        assert PromptCategory.LONG in config.prompt_categories

    def test_custom_prompts(self):
        config = BenchmarkConfig(
            model_path="test",
            prompt_categories=[PromptCategory.CUSTOM],
            custom_prompts=["Hello world", "Test prompt"],
        )
        assert len(config.custom_prompts) == 2

    def test_batch_sizes(self):
        config = BenchmarkConfig(model_path="test", batch_sizes=[1, 2, 4, 8])
        assert config.batch_sizes == [1, 2, 4, 8]

    def test_profiling_interval_minimum(self):
        config = BenchmarkConfig(model_path="test", profiling_interval_ms=50)
        assert config.profiling_interval_ms == 50

    def test_config_serialization(self):
        config = BenchmarkConfig(model_path="test-model", max_new_tokens=64)
        data = config.model_dump()
        assert data["model_path"] == "test-model"
        assert data["max_new_tokens"] == 64
        restored = BenchmarkConfig(**data)
        assert restored.model_path == config.model_path


class TestModelInfo:
    """Tests for ModelInfo model."""

    def test_huggingface_model_info(self):
        info = ModelInfo(
            name="meta-llama/Llama-2-7b-hf",
            format=ModelFormat.HUGGINGFACE,
            parameters_billion=6.74,
            dtype="bfloat16",
            context_length=4096,
            vocab_size=32000,
            architecture="LlamaForCausalLM",
        )
        assert info.name == "meta-llama/Llama-2-7b-hf"
        assert info.format == "huggingface"
        assert info.parameters_billion == 6.74

    def test_gguf_model_info(self):
        info = ModelInfo(
            name="llama-2-7b-Q4_K_M",
            format=ModelFormat.GGUF,
            quantization="Q4_K_M",
            dtype="gguf-quantized",
            file_size_gb=4.08,
        )
        assert info.quantization == "Q4_K_M"
        assert info.file_size_gb == 4.08

    def test_gptq_model_info(self):
        info = ModelInfo(
            name="TheBloke/Llama-2-7B-GPTQ",
            format=ModelFormat.GPTQ,
            quantization="GPTQ",
            parameters_billion=6.74,
        )
        assert info.format == "gptq"


class TestRunResult:
    """Tests for RunResult model."""

    def test_run_result_creation(self):
        run = RunResult(
            run_id=0,
            prompt_category=PromptCategory.SHORT,
            prompt_tokens=10,
            generated_tokens=128,
            total_time_sec=2.5,
            prompt_processing_time_sec=0.1,
            generation_time_sec=2.4,
            time_to_first_token_sec=0.15,
            peak_vram_mb=4500.0,
            tokens_per_second=53.3,
            prompt_tokens_per_second=100.0,
        )
        assert run.run_id == 0
        assert run.tokens_per_second == 53.3
        assert run.generated_tokens == 128

    def test_run_result_serialization(self):
        run = RunResult(
            run_id=1,
            prompt_category=PromptCategory.MEDIUM,
            prompt_tokens=50,
            generated_tokens=100,
            total_time_sec=3.0,
            prompt_processing_time_sec=0.5,
            generation_time_sec=2.5,
            time_to_first_token_sec=0.6,
            peak_vram_mb=5000.0,
            tokens_per_second=40.0,
            prompt_tokens_per_second=100.0,
        )
        data = run.model_dump()
        assert data["run_id"] == 1
        assert data["tokens_per_second"] == 40.0


class TestLatencyStats:
    """Tests for LatencyStats model."""

    def test_latency_stats(self):
        stats = LatencyStats(
            mean_ms=250.5,
            median_ms=240.0,
            p50_ms=240.0,
            p95_ms=350.0,
            p99_ms=420.0,
            p999_ms=500.0,
            min_ms=200.0,
            max_ms=550.0,
            std_dev_ms=45.0,
            samples=50,
        )
        assert stats.mean_ms == 250.5
        assert stats.p95_ms == 350.0
        assert stats.samples == 50


class TestThroughputStats:
    """Tests for ThroughputStats model."""

    def test_throughput_stats(self):
        stats = ThroughputStats(
            prompt_tokens_per_sec=500.0,
            generation_tokens_per_sec=45.0,
            total_tokens_per_sec=60.0,
            time_to_first_token_ms=150.0,
            batch_throughput_tokens_per_sec=180.0,
        )
        assert stats.generation_tokens_per_sec == 45.0
        assert stats.time_to_first_token_ms == 150.0


class TestBenchmarkRunner:
    """Tests for BenchmarkRunner."""

    def _make_config(self, **kwargs):
        defaults = {
            "model_path": "test-model",
            "num_runs": 3,
            "warmup_runs": 0,
            "prompt_categories": [PromptCategory.SHORT],
            "gpu_profiling": False,
        }
        defaults.update(kwargs)
        return BenchmarkConfig(**defaults)

    def test_runner_initialization(self):
        config = self._make_config()
        runner = BenchmarkRunner(config)
        assert runner.config.model_path == "test-model"
        assert runner._model is None

    def test_get_prompts_short(self):
        config = self._make_config()
        runner = BenchmarkRunner(config)
        prompts = runner._get_prompts(PromptCategory.SHORT)
        assert len(prompts) > 0
        assert all(isinstance(p, str) for p in prompts)

    def test_get_prompts_medium(self):
        config = self._make_config()
        runner = BenchmarkRunner(config)
        prompts = runner._get_prompts(PromptCategory.MEDIUM)
        assert len(prompts) > 0
        for p in prompts:
            assert len(p) > 50

    def test_get_prompts_long(self):
        config = self._make_config()
        runner = BenchmarkRunner(config)
        prompts = runner._get_prompts(PromptCategory.LONG)
        assert len(prompts) > 0
        for p in prompts:
            assert len(p) > 200

    def test_get_prompts_custom(self):
        config = self._make_config(
            prompt_categories=[PromptCategory.CUSTOM],
            custom_prompts=["Custom prompt 1", "Custom prompt 2"],
        )
        runner = BenchmarkRunner(config)
        prompts = runner._get_prompts(PromptCategory.CUSTOM)
        assert prompts == ["Custom prompt 1", "Custom prompt 2"]

    def test_compute_latency_stats(self):
        config = self._make_config()
        runner = BenchmarkRunner(config)
        runs = [
            RunResult(
                run_id=i,
                prompt_category=PromptCategory.SHORT,
                prompt_tokens=10,
                generated_tokens=50,
                total_time_sec=0.5 + i * 0.1,
                prompt_processing_time_sec=0.05,
                generation_time_sec=0.45 + i * 0.1,
                time_to_first_token_sec=0.06,
                peak_vram_mb=4000.0,
                tokens_per_second=50.0 - i * 5,
                prompt_tokens_per_second=200.0,
            )
            for i in range(10)
        ]
        stats = runner._compute_latency_stats(runs)
        assert stats.samples == 10
        assert stats.min_ms <= stats.p50_ms <= stats.p95_ms <= stats.p99_ms <= stats.max_ms
        assert stats.mean_ms > 0
        assert stats.std_dev_ms >= 0

    def test_compute_throughput_stats(self):
        config = self._make_config()
        runner = BenchmarkRunner(config)
        runs = [
            RunResult(
                run_id=i,
                prompt_category=PromptCategory.SHORT,
                prompt_tokens=10,
                generated_tokens=50,
                total_time_sec=1.0,
                prompt_processing_time_sec=0.1,
                generation_time_sec=0.9,
                time_to_first_token_sec=0.12,
                peak_vram_mb=4000.0,
                tokens_per_second=55.0,
                prompt_tokens_per_second=100.0,
            )
            for i in range(5)
        ]
        stats = runner._compute_throughput_stats(runs)
        assert stats.generation_tokens_per_sec > 0
        assert stats.prompt_tokens_per_sec > 0
        assert stats.time_to_first_token_ms > 0

    def test_compare_results(self):
        r1 = BenchmarkResult(
            model_info=ModelInfo(name="Model-A", format=ModelFormat.HUGGINGFACE, dtype="float16"),
            config=BenchmarkConfig(model_path="model-a"),
            throughput=ThroughputStats(
                prompt_tokens_per_sec=500, generation_tokens_per_sec=50,
                total_tokens_per_sec=60, time_to_first_token_ms=100,
            ),
            latency=LatencyStats(
                mean_ms=200, median_ms=190, p50_ms=190, p95_ms=300,
                p99_ms=400, p999_ms=450, min_ms=150, max_ms=500, std_dev_ms=50, samples=10,
            ),
            peak_vram_mb=5000,
        )
        r2 = BenchmarkResult(
            model_info=ModelInfo(name="Model-B", format=ModelFormat.GGUF, dtype="gguf"),
            config=BenchmarkConfig(model_path="model-b"),
            throughput=ThroughputStats(
                prompt_tokens_per_sec=300, generation_tokens_per_sec=80,
                total_tokens_per_sec=90, time_to_first_token_ms=50,
            ),
            latency=LatencyStats(
                mean_ms=150, median_ms=140, p50_ms=140, p95_ms=200,
                p99_ms=250, p999_ms=280, min_ms=100, max_ms=300, std_dev_ms=30, samples=10,
            ),
            peak_vram_mb=3000,
        )
        comparison = BenchmarkRunner.compare_results([r1, r2])
        assert len(comparison["models"]) == 2
        assert "generation_speed" in comparison["rankings"]
        gen_ranking = comparison["rankings"]["generation_speed"]
        assert gen_ranking[1] == 1  # Model-B is faster

    def test_system_info_collection(self):
        config = self._make_config()
        runner = BenchmarkRunner(config)
        info = runner._get_system_info()
        assert "platform" in info
        assert "python_version" in info


class TestBenchmarkResult:
    """Tests for BenchmarkResult serialization."""

    def test_full_result_serialization(self):
        result = BenchmarkResult(
            model_info=ModelInfo(
                name="test-model", format=ModelFormat.HUGGINGFACE, dtype="float16"
            ),
            config=BenchmarkConfig(model_path="test-model"),
            runs=[
                RunResult(
                    run_id=0, prompt_category=PromptCategory.SHORT,
                    prompt_tokens=10, generated_tokens=50, total_time_sec=1.0,
                    prompt_processing_time_sec=0.1, generation_time_sec=0.9,
                    time_to_first_token_sec=0.12, peak_vram_mb=4000,
                    tokens_per_second=55.0, prompt_tokens_per_second=100.0,
                )
            ],
            peak_vram_mb=4000,
            total_benchmark_time_sec=10.0,
        )
        data = result.model_dump()
        assert data["model_info"]["name"] == "test-model"
        assert len(data["runs"]) == 1

        json_str = json.dumps(data, default=str)
        assert "test-model" in json_str

        restored = BenchmarkResult(**json.loads(json_str))
        assert restored.model_info.name == "test-model"
        assert len(restored.runs) == 1

    def test_empty_result(self):
        result = BenchmarkResult(
            model_info=ModelInfo(name="empty", format=ModelFormat.GGUF, dtype="gguf"),
            config=BenchmarkConfig(model_path="empty"),
        )
        assert len(result.runs) == 0
        assert result.peak_vram_mb == 0.0
        assert result.errors == []
