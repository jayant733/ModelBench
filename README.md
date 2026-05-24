# ModelBench

**Automated LLM Benchmarking on GPU**

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![CUDA](https://img.shields.io/badge/CUDA-11.8%2B-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Benchmark local Large Language Models with precision: token generation speed (`tok/s`), prompt processing throughput, Time to First Token (TTFT), latency percentiles (`P50`/`P95`/`P99`/`P99.9`), and real-time GPU VRAM profiling.

---

## Overview

**ModelBench** is a benchmarking suite for local LLMs running on NVIDIA GPUs. It standardizes warmup runs, multi-prompt length testing (`short`, `medium`, `long`, `custom`), hardware profiling via NVML/PyTorch, and exportable reports across HTML (with inline SVG charts), JSON, Markdown, and CSV.

## Architecture

```
+------------------------------------------------------------------+
|                        ModelBench CLI                            |
|  modelbench run | compare | report | gpu-info | list-formats     |
+------------------------------------------------------------------+
         |              |              |              |
         v              v              v              v
+----------------+ +----------+ +-----------+ +-------------+
| BenchmarkRunner| | Comparer | | Reporter  | | GPU Profiler|
|                | |          | |           | |             |
| - warmup       | | - multi  | | - HTML    | | - VRAM      |
| - multi-prompt | |   model  | | - JSON    | | - Util %    |
| - batch test   | |   bench  | | - Markdown| | - Temp      |
| - TTFT         | | - ranking| | - CSV     | | - Power     |
| - percentiles  | |          | | - SVG     | | - Timeline  |
+-------+--------+ +----+-----+ +----+------+ +------+------+
        |                |            |               |
        v                v            v               v
+------------------------------------------------------------------+
|                     Model Loader (Unified)                       |
|  HuggingFace (safetensors, bf16) | GGUF (llama.cpp) | GPTQ/AWQ   |
+------------------------------------------------------------------+
         |                    |                   |
         v                    v                   v
+------------------------------------------------------------------+
|                    GPU (NVIDIA CUDA)                             |
+------------------------------------------------------------------+
```

## Key Features

- **Multi-Format Support**: HuggingFace Transformers, GGUF (`llama-cpp-python`), GPTQ (`auto-gptq`), and AWQ
- **Comprehensive Metrics**: Generation tokens/sec, prompt processing speed, TTFT, and P50/P95/P99/P99.9 latency percentiles
- **GPU Profiling**: Real-time VRAM timeline, GPU utilization, temperature, power draw, and CUDA event timing
- **Rich Reports**: Standalone HTML reports with inline SVG charts, JSON, Markdown, and CSV
- **Multi-Model Comparison**: Side-by-side comparison reports and ranked metric summaries
- **Auto-Detection**: Infers model format from file extension or repository name

## Example Output

```
================================================================
MODEL: meta-llama/Llama-2-7b-hf (bfloat16)
GPU: NVIDIA RTX 4090 (24GB)
================================================================

  Generation Speed:    52.3 tok/s
  Prompt Processing:   487.1 tok/s
  Time to First Token: 68.2 ms
  Peak VRAM:           13,847 MB

  Latency Percentiles:
  +----------+------------+
  | P50      |  1,412 ms  |
  | P95      |  2,034 ms  |
  | P99      |  2,198 ms  |
  | P99.9    |  2,389 ms  |
  +----------+------------+
```

## Installation

```bash
# Clone the repository
git clone https://github.com/jayantzexovo/ModelBench.git
cd ModelBench

# Install in editable mode
pip install -e .

# With GGUF support
pip install -e ".[gguf]"

# With all optional dependencies
pip install -e ".[all]"
```

## Quick Start

```bash
# Benchmark a HuggingFace model
modelbench run meta-llama/Llama-2-7b-hf

# Benchmark a local GGUF model
modelbench run ./models/llama-2-7b.Q4_K_M.gguf

# Compare multiple models
modelbench compare meta-llama/Llama-2-7b-hf ./models/llama-2-7b.Q4_K_M.gguf

# Regenerate reports from a saved JSON result
modelbench report benchmark_result.json --formats html,markdown

# Inspect detected GPU details
modelbench gpu-info
```

## Python API

```python
from modelbench import BenchmarkRunner, ReportGenerator
from modelbench.models import BenchmarkConfig, PromptCategory

config = BenchmarkConfig(
    model_path="meta-llama/Llama-2-7b-hf",
    max_new_tokens=128,
    num_runs=5,
    warmup_runs=2,
    prompt_categories=[PromptCategory.SHORT, PromptCategory.MEDIUM],
    gpu_profiling=True,
)

runner = BenchmarkRunner(config)
result = runner.run()

print(f"Generation: {result.throughput.generation_tokens_per_sec:.1f} tok/s")
print(f"TTFT: {result.throughput.time_to_first_token_ms:.1f} ms")
print(f"P99 Latency: {result.latency.p99_ms:.2f} ms")
print(f"Peak VRAM: {result.peak_vram_mb:.0f} MB")

reporter = ReportGenerator(result)
reporter.generate_all("./reports")
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `modelbench run <model>` | Benchmark a single model |
| `modelbench compare <m1> <m2> ...` | Compare multiple models |
| `modelbench report <json>` | Generate reports from JSON |
| `modelbench gpu-info` | Display GPU information |
| `modelbench list-formats` | List supported model formats |

## Supported Model Formats

| Format | Backend | Detection | Example |
|--------|---------|-----------|---------|
| HuggingFace | `transformers` | Default | `meta-llama/Llama-2-7b-hf` |
| GGUF | `llama-cpp-python` | `.gguf` extension | `model.Q4_K_M.gguf` |
| GPTQ | `auto-gptq` | `gptq` in name | `TheBloke/Model-GPTQ` |
| AWQ | `transformers` | `awq` in name | `TheBloke/Model-AWQ` |

## Testing

```bash
pip install -e ".[dev]"
pytest -v
```

## Author

**Jayant Sharma**
- GitHub: [@jayantzexovo](https://github.com/jayantzexovo)
- Email: jayant.sharma2023@vitstudent.ac.in

## License

MIT License - see [LICENSE](LICENSE) for details.
