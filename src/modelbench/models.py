"""
Pydantic data models for ModelBench.

Author: Jayant Sharma
"""

from __future__ import annotations

import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ModelFormat(str, Enum):
    """Supported model formats."""
    HUGGINGFACE = "huggingface"
    GGUF = "gguf"
    GPTQ = "gptq"
    AWQ = "awq"


class PromptCategory(str, Enum):
    """Prompt length categories for benchmarking."""
    SHORT = "short"
    MEDIUM = "medium"
    LONG = "long"
    CUSTOM = "custom"


class ModelInfo(BaseModel):
    """Information about the loaded model."""
    name: str = Field(..., description="Model name or path")
    format: ModelFormat = Field(..., description="Model format type")
    parameters_billion: Optional[float] = Field(None, description="Estimated parameter count in billions")
    quantization: Optional[str] = Field(None, description="Quantization method (e.g., Q4_K_M, 4bit-128g)")
    dtype: str = Field(default="float16", description="Data type used for inference")
    context_length: int = Field(default=2048, description="Maximum context length")
    vocab_size: Optional[int] = Field(None, description="Vocabulary size")
    architecture: Optional[str] = Field(None, description="Model architecture name")
    file_size_gb: Optional[float] = Field(None, description="Model file size in GB")

    model_config = ConfigDict(use_enum_values=True)


class GPUSnapshot(BaseModel):
    """Single GPU metrics snapshot."""
    timestamp: float = Field(..., description="Unix timestamp of the snapshot")
    gpu_utilization_pct: float = Field(..., ge=0, le=100, description="GPU core utilization percentage")
    vram_used_mb: float = Field(..., ge=0, description="VRAM used in MB")
    vram_total_mb: float = Field(..., ge=0, description="Total VRAM in MB")
    temperature_c: float = Field(..., description="GPU temperature in Celsius")
    power_draw_w: float = Field(..., ge=0, description="Power draw in Watts")
    power_limit_w: float = Field(..., ge=0, description="Power limit in Watts")
    memory_bandwidth_pct: Optional[float] = Field(None, ge=0, le=100, description="Memory bandwidth utilization")
    clock_speed_mhz: Optional[int] = Field(None, description="Current GPU clock speed in MHz")
    memory_clock_mhz: Optional[int] = Field(None, description="Current memory clock speed in MHz")

    @property
    def vram_utilization_pct(self) -> float:
        if self.vram_total_mb == 0:
            return 0.0
        return (self.vram_used_mb / self.vram_total_mb) * 100.0


class LatencyStats(BaseModel):
    """Latency statistics for a benchmark run."""
    mean_ms: float = Field(..., ge=0, description="Mean latency in milliseconds")
    median_ms: float = Field(..., ge=0, description="Median latency (P50)")
    p50_ms: float = Field(..., ge=0, description="50th percentile latency")
    p95_ms: float = Field(..., ge=0, description="95th percentile latency")
    p99_ms: float = Field(..., ge=0, description="99th percentile latency")
    p999_ms: float = Field(..., ge=0, description="99.9th percentile latency")
    min_ms: float = Field(..., ge=0, description="Minimum latency")
    max_ms: float = Field(..., ge=0, description="Maximum latency")
    std_dev_ms: float = Field(..., ge=0, description="Standard deviation")
    samples: int = Field(..., ge=1, description="Number of latency samples")


class ThroughputStats(BaseModel):
    """Throughput statistics."""
    prompt_tokens_per_sec: float = Field(..., ge=0, description="Prompt processing speed in tokens/sec")
    generation_tokens_per_sec: float = Field(..., ge=0, description="Generation speed in tokens/sec")
    total_tokens_per_sec: float = Field(..., ge=0, description="Total throughput in tokens/sec")
    time_to_first_token_ms: float = Field(..., ge=0, description="Time to first token (TTFT) in ms")
    batch_throughput_tokens_per_sec: Optional[float] = Field(None, description="Batch throughput")


class RunResult(BaseModel):
    """Result of a single benchmark run."""
    run_id: int = Field(..., ge=0, description="Run index")
    prompt_category: PromptCategory = Field(..., description="Prompt category used")
    prompt_tokens: int = Field(..., ge=0, description="Number of prompt tokens")
    generated_tokens: int = Field(..., ge=0, description="Number of generated tokens")
    total_time_sec: float = Field(..., ge=0, description="Total inference time in seconds")
    prompt_processing_time_sec: float = Field(..., ge=0, description="Prompt processing time")
    generation_time_sec: float = Field(..., ge=0, description="Generation time")
    time_to_first_token_sec: float = Field(..., ge=0, description="Time to first token")
    peak_vram_mb: float = Field(..., ge=0, description="Peak VRAM during run")
    tokens_per_second: float = Field(..., ge=0, description="Generation tokens per second")
    prompt_tokens_per_second: float = Field(..., ge=0, description="Prompt processing tokens per second")

    model_config = ConfigDict(use_enum_values=True)


class BenchmarkConfig(BaseModel):
    """Configuration for a benchmark session."""
    model_path: str = Field(..., description="Path or HuggingFace model ID")
    model_format: Optional[ModelFormat] = Field(None, description="Force model format (auto-detect if None)")
    max_new_tokens: int = Field(default=128, ge=1, description="Max tokens to generate per prompt")
    num_runs: int = Field(default=5, ge=1, description="Number of runs for statistical stability")
    warmup_runs: int = Field(default=2, ge=0, description="Number of warmup runs (discarded)")
    prompt_categories: List[PromptCategory] = Field(
        default=[PromptCategory.SHORT, PromptCategory.MEDIUM, PromptCategory.LONG],
        description="Prompt categories to test"
    )
    custom_prompts: Optional[List[str]] = Field(None, description="Custom prompts to benchmark")
    batch_sizes: List[int] = Field(default=[1], description="Batch sizes to test")
    gpu_device: int = Field(default=0, ge=0, description="GPU device index")
    dtype: str = Field(default="auto", description="Data type: auto, float16, bfloat16, float32")
    gpu_profiling: bool = Field(default=True, description="Enable GPU profiling during runs")
    profiling_interval_ms: int = Field(default=100, ge=10, description="GPU profiling interval in ms")
    temperature: float = Field(default=0.0, ge=0, le=2.0, description="Sampling temperature")
    top_p: float = Field(default=1.0, ge=0, le=1.0, description="Top-p sampling")
    repetition_penalty: float = Field(default=1.0, ge=1.0, description="Repetition penalty")
    context_length: int = Field(default=2048, ge=128, description="Maximum context length")
    output_dir: str = Field(default="./benchmarks", description="Output directory for reports")

    model_config = ConfigDict(use_enum_values=True)

    @field_validator("dtype")
    @classmethod
    def validate_dtype(cls, v: str) -> str:
        valid = {"auto", "float16", "bfloat16", "float32", "int8", "int4"}
        if v not in valid:
            raise ValueError(f"dtype must be one of {valid}")
        return v


class BenchmarkResult(BaseModel):
    """Complete benchmark result for a model."""
    model_info: ModelInfo = Field(..., description="Model information")
    config: BenchmarkConfig = Field(..., description="Benchmark configuration")
    runs: List[RunResult] = Field(default_factory=list, description="Individual run results")
    latency: Optional[LatencyStats] = Field(None, description="Aggregated latency stats")
    throughput: Optional[ThroughputStats] = Field(None, description="Aggregated throughput stats")
    gpu_snapshots: List[GPUSnapshot] = Field(default_factory=list, description="GPU profiling snapshots")
    peak_vram_mb: float = Field(default=0.0, ge=0, description="Overall peak VRAM usage")
    total_benchmark_time_sec: float = Field(default=0.0, ge=0, description="Total benchmark duration")
    timestamp: str = Field(
        default_factory=lambda: datetime.datetime.now().isoformat(),
        description="Benchmark timestamp"
    )
    system_info: Dict[str, Any] = Field(default_factory=dict, description="System information")
    errors: List[str] = Field(default_factory=list, description="Errors encountered")

    model_config = ConfigDict(use_enum_values=True)
