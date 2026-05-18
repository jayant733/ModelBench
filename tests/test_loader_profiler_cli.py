"""
Tests for ModelLoader, GPUProfiler, and CLI helpers.

Author: Jayant Sharma
"""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from modelbench.cli import main
from modelbench.loader import ModelLoader
from modelbench.models import GPUSnapshot, ModelFormat
from modelbench.profiler import GPUProfiler


class TestModelLoaderDetection:
    """Tests for format detection and prompt helpers."""

    def test_detect_gguf_extension(self):
        assert ModelLoader._detect_format("llama-2-7b.Q4_K_M.gguf") == ModelFormat.GGUF

    def test_detect_gguf_directory(self, tmp_path: Path):
        (tmp_path / "weights.gguf").write_bytes(b"GGUF")
        assert ModelLoader._detect_format(str(tmp_path)) == ModelFormat.GGUF

    def test_detect_gptq(self):
        assert ModelLoader._detect_format("TheBloke/Llama-2-7B-GPTQ") == ModelFormat.GPTQ

    def test_detect_awq(self):
        assert ModelLoader._detect_format("TheBloke/Mistral-7B-AWQ") == ModelFormat.AWQ

    def test_detect_huggingface_default(self):
        assert ModelLoader._detect_format("meta-llama/Llama-2-7b-hf") == ModelFormat.HUGGINGFACE

    def test_get_default_prompts_fallback(self):
        short_prompt = ModelLoader.get_default_prompts("short")
        assert len(short_prompt) > 0
        assert ModelLoader.get_default_prompts("unknown") == short_prompt


class TestGPUProfilerSummary:
    """Tests for GPUProfiler summary and timeline helpers."""

    def test_empty_summary(self):
        summary = GPUProfiler.summarize_snapshots([])
        assert summary["num_snapshots"] == 0
        assert summary["peak_vram_mb"] == 0.0
        assert summary["vram_timeline"] == []

    def test_summarize_snapshots(self):
        snapshots = [
            GPUSnapshot(
                timestamp=100.0,
                gpu_utilization_pct=40.0,
                vram_used_mb=2048.0,
                vram_total_mb=8192.0,
                temperature_c=60.0,
                power_draw_w=120.0,
                power_limit_w=300.0,
            ),
            GPUSnapshot(
                timestamp=101.5,
                gpu_utilization_pct=80.0,
                vram_used_mb=4096.0,
                vram_total_mb=8192.0,
                temperature_c=70.0,
                power_draw_w=220.0,
                power_limit_w=300.0,
            ),
        ]
        summary = GPUProfiler.summarize_snapshots(snapshots)
        assert summary["num_snapshots"] == 2
        assert summary["peak_vram_mb"] == 4096.0
        assert summary["avg_gpu_util_pct"] == 60.0
        assert summary["max_temperature_c"] == 70.0
        assert summary["duration_sec"] == 1.5
        assert len(summary["vram_timeline"]) == 2

    def test_vram_timeline_and_reset(self):
        profiler = GPUProfiler(device_index=0, interval_ms=50)
        profiler._snapshots = [
            GPUSnapshot(
                timestamp=10.0,
                gpu_utilization_pct=50.0,
                vram_used_mb=1000.0,
                vram_total_mb=8000.0,
                temperature_c=55.0,
                power_draw_w=100.0,
                power_limit_w=250.0,
            )
        ]
        assert profiler.get_vram_timeline() == [(0.0, 1000.0)]
        profiler.reset()
        assert profiler.get_snapshots() == []


class TestCLICommands:
    """Tests for CLI entrypoints."""

    def test_list_formats(self, capsys):
        with patch.object(sys, "argv", ["modelbench", "list-formats"]):
            main()
        captured = capsys.readouterr()
        assert "Supported Model Formats" in captured.out
        assert "huggingface" in captured.out
        assert "gguf" in captured.out

    def test_report_command_from_json(self, tmp_path: Path, capsys):
        sample = {
            "model_info": {"name": "demo/model", "format": "huggingface", "dtype": "float16"},
            "config": {"model_path": "demo/model"},
            "runs": [],
            "peak_vram_mb": 1024.0,
            "total_benchmark_time_sec": 1.0,
        }
        in_file = tmp_path / "result.json"
        in_file.write_text(json.dumps(sample), encoding="utf-8")
        out_dir = tmp_path / "out"

        with patch.object(
            sys,
            "argv",
            ["modelbench", "report", str(in_file), "--formats", "json,markdown", "-o", str(out_dir)],
        ):
            main()

        captured = capsys.readouterr()
        assert "Reports generated:" in captured.out
        assert (out_dir / "demo_model_report.json").exists()
        assert (out_dir / "demo_model_report.md").exists()
