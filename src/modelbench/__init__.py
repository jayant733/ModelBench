"""
ModelBench - Automated LLM Benchmarking on GPU
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A comprehensive benchmarking framework for local Large Language Models.
Supports HuggingFace Transformers, GGUF (llama.cpp), and GPTQ models.

Author: Jayant Sharma
GitHub: https://github.com/jayantzexovo/ModelBench

Usage:
    >>> from modelbench import BenchmarkRunner, GPUProfiler, ReportGenerator
    >>> runner = BenchmarkRunner(model_path="meta-llama/Llama-2-7b-hf")
    >>> results = runner.run()
    >>> ReportGenerator(results).to_html("report.html")
"""

__version__ = "0.8.0"
__author__ = "Jayant Sharma"
__email__ = "jayant.sharma2023@vitstudent.ac.in"
__url__ = "https://github.com/jayantzexovo/ModelBench"
__license__ = "MIT"

from modelbench.models import (
    BenchmarkConfig,
    BenchmarkResult,
    GPUSnapshot,
    LatencyStats,
    ModelInfo,
    RunResult,
    ThroughputStats,
)
from modelbench.runner import BenchmarkRunner
from modelbench.profiler import GPUProfiler
from modelbench.reporter import ReportGenerator
from modelbench.loader import ModelLoader

__all__ = [
    "BenchmarkRunner",
    "GPUProfiler",
    "ReportGenerator",
    "ModelLoader",
    "BenchmarkConfig",
    "BenchmarkResult",
    "GPUSnapshot",
    "LatencyStats",
    "ModelInfo",
    "RunResult",
    "ThroughputStats",
]
