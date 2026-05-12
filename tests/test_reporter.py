"""
Tests for ModelBench reporter module.

Author: Jayant Sharma
"""

import json
import os
import tempfile
from pathlib import Path

import pytest

from modelbench.models import (
    BenchmarkConfig,
    BenchmarkResult,
    GPUSnapshot,
    LatencyStats,
    ModelFormat,
    ModelInfo,
    PromptCategory,
    RunResult,
    ThroughputStats,
)
from modelbench.reporter import ReportGenerator


@pytest.fixture
def sample_result():
    """Create a sample benchmark result for testing."""
    runs = [
        RunResult(
            run_id=i,
            prompt_category=PromptCategory.SHORT if i < 3 else PromptCategory.MEDIUM,
            prompt_tokens=10 + i * 5,
            generated_tokens=50 + i * 10,
            total_time_sec=1.0 + i * 0.2,
            prompt_processing_time_sec=0.05 + i * 0.01,
            generation_time_sec=0.95 + i * 0.19,
            time_to_first_token_sec=0.06 + i * 0.01,
            peak_vram_mb=4000 + i * 100,
            tokens_per_second=52.0 - i * 2,
            prompt_tokens_per_second=200.0 - i * 10,
        )
        for i in range(6)
    ]

    gpu_snapshots = [
        GPUSnapshot(
            timestamp=1700000000.0 + i * 0.1,
            gpu_utilization_pct=min(100.0, 70 + i * 1.5),
            vram_used_mb=4000 + i * 50,
            vram_total_mb=8192,
            temperature_c=65 + i,
            power_draw_w=200 + i * 5,
            power_limit_w=350,
        )
        for i in range(20)
    ]

    return BenchmarkResult(
        model_info=ModelInfo(
            name="meta-llama/Llama-2-7b-hf",
            format=ModelFormat.HUGGINGFACE,
            parameters_billion=6.74,
            dtype="bfloat16",
            context_length=4096,
            vocab_size=32000,
            architecture="LlamaForCausalLM",
        ),
        config=BenchmarkConfig(model_path="meta-llama/Llama-2-7b-hf"),
        runs=runs,
        latency=LatencyStats(
            mean_ms=1500,
            median_ms=1400,
            p50_ms=1400,
            p95_ms=2000,
            p99_ms=2200,
            p999_ms=2400,
            min_ms=1000,
            max_ms=2500,
            std_dev_ms=300,
            samples=6,
        ),
        throughput=ThroughputStats(
            prompt_tokens_per_sec=180,
            generation_tokens_per_sec=48,
            total_tokens_per_sec=55,
            time_to_first_token_ms=70,
        ),
        gpu_snapshots=gpu_snapshots,
        peak_vram_mb=4500,
        total_benchmark_time_sec=15.0,
        system_info={
            "platform": "Linux-6.1.0-x86_64",
            "python_version": "3.10.12",
            "gpu_name": "NVIDIA RTX 4090",
            "gpu_vram_gb": 24.0,
        },
    )


@pytest.fixture
def second_result():
    """Create a second sample result for comparison testing."""
    runs = [
        RunResult(
            run_id=i,
            prompt_category=PromptCategory.SHORT,
            prompt_tokens=10,
            generated_tokens=50,
            total_time_sec=0.8,
            prompt_processing_time_sec=0.03,
            generation_time_sec=0.77,
            time_to_first_token_sec=0.04,
            peak_vram_mb=3000,
            tokens_per_second=65.0,
            prompt_tokens_per_second=333.0,
        )
        for i in range(3)
    ]
    return BenchmarkResult(
        model_info=ModelInfo(
            name="TheBloke/Llama-2-7B-GGUF-Q4_K_M",
            format=ModelFormat.GGUF,
            quantization="Q4_K_M",
            dtype="gguf-quantized",
            file_size_gb=4.08,
        ),
        config=BenchmarkConfig(model_path="llama-2-7b.Q4_K_M.gguf"),
        runs=runs,
        latency=LatencyStats(
            mean_ms=800, median_ms=790, p50_ms=790, p95_ms=850,
            p99_ms=900, p999_ms=950, min_ms=750, max_ms=1000,
            std_dev_ms=50, samples=3,
        ),
        throughput=ThroughputStats(
            prompt_tokens_per_sec=333, generation_tokens_per_sec=65,
            total_tokens_per_sec=75, time_to_first_token_ms=40,
        ),
        peak_vram_mb=3000,
        total_benchmark_time_sec=5.0,
    )


class TestReportGenerator:
    """Tests for ReportGenerator."""

    def test_init(self, sample_result):
        gen = ReportGenerator(sample_result)
        assert gen.result is sample_result
        assert gen.comparison_results == []

    def test_init_with_comparison(self, sample_result, second_result):
        gen = ReportGenerator(sample_result, comparison_results=[second_result])
        assert len(gen.comparison_results) == 1

    def test_to_json(self, sample_result):
        gen = ReportGenerator(sample_result)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = gen.to_json(os.path.join(tmpdir, "report.json"))
            assert os.path.exists(path)
            with open(path) as f:
                data = json.load(f)
            assert data["model_info"]["name"] == "meta-llama/Llama-2-7b-hf"
            assert "_meta" in data
            assert data["_meta"]["author"] == "Jayant Sharma"

    def test_to_markdown(self, sample_result):
        gen = ReportGenerator(sample_result)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = gen.to_markdown(os.path.join(tmpdir, "report.md"))
            assert os.path.exists(path)
            with open(path) as f:
                content = f.read()
            assert "ModelBench Report" in content
            assert "Llama-2-7b" in content
            assert "48.0 tok/s" in content
            assert "Jayant Sharma" in content

    def test_to_csv(self, sample_result):
        gen = ReportGenerator(sample_result)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = gen.to_csv(os.path.join(tmpdir, "report.csv"))
            assert os.path.exists(path)
            with open(path) as f:
                lines = f.readlines()
            assert len(lines) == 7  # header + 6 runs
            header = lines[0].strip()
            assert "run_id" in header
            assert "tokens_per_second" in header

    def test_to_html(self, sample_result):
        gen = ReportGenerator(sample_result)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = gen.to_html(os.path.join(tmpdir, "report.html"))
            assert os.path.exists(path)
            with open(path) as f:
                content = f.read()
            assert "<!DOCTYPE html>" in content or "<html" in content
            assert "ModelBench" in content
            assert "Llama-2-7b" in content
            assert "Jayant Sharma" in content
            assert "jayantzexovo/ModelBench" in content

    def test_generate_all(self, sample_result):
        gen = ReportGenerator(sample_result)
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = gen.generate_all(tmpdir)
            assert "html" in paths
            assert "json" in paths
            assert "markdown" in paths
            assert "csv" in paths
            for path in paths.values():
                assert os.path.exists(path)

    def test_comparison_html(self, sample_result, second_result):
        gen = ReportGenerator(sample_result, comparison_results=[second_result])
        with tempfile.TemporaryDirectory() as tmpdir:
            path = gen.generate_comparison_html(os.path.join(tmpdir, "compare.html"))
            assert os.path.exists(path)
            with open(path) as f:
                content = f.read()
            assert "Comparison" in content
            assert "Llama-2-7b" in content
            assert "svg" in content.lower()

    def test_bar_chart_svg(self, sample_result):
        gen = ReportGenerator(sample_result)
        svg = gen._generate_bar_chart_svg(
            labels=["A", "B", "C"],
            values=[10.0, 25.0, 15.0],
            title="Test Chart",
            unit="tok/s",
        )
        assert "<svg" in svg
        assert "Test Chart" in svg
        assert "</svg>" in svg

    def test_bar_chart_empty(self, sample_result):
        gen = ReportGenerator(sample_result)
        svg = gen._generate_bar_chart_svg([], [], title="Empty")
        assert svg == ""

    def test_line_chart_svg(self, sample_result):
        gen = ReportGenerator(sample_result)
        points = [(0.0, 100.0), (1.0, 200.0), (2.0, 150.0), (3.0, 300.0)]
        svg = gen._generate_line_chart_svg(
            points, title="Test Line", x_label="Time", y_label="Value"
        )
        assert "<svg" in svg
        assert "Test Line" in svg
        assert "<polyline" in svg

    def test_line_chart_insufficient_points(self, sample_result):
        gen = ReportGenerator(sample_result)
        svg = gen._generate_line_chart_svg([(0.0, 100.0)])
        assert svg == ""

    def test_latency_chart(self, sample_result):
        gen = ReportGenerator(sample_result)
        svg = gen._generate_latency_chart()
        assert "<svg" in svg
        assert "Latency" in svg

    def test_vram_chart(self, sample_result):
        gen = ReportGenerator(sample_result)
        svg = gen._generate_vram_chart()
        assert "<svg" in svg
        assert "VRAM" in svg

    def test_output_directory_creation(self, sample_result):
        gen = ReportGenerator(sample_result)
        with tempfile.TemporaryDirectory() as tmpdir:
            nested = os.path.join(tmpdir, "deep", "nested", "dir")
            path = gen.to_json(os.path.join(nested, "report.json"))
            assert os.path.exists(path)
