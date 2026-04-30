"""
CLI interface for ModelBench.
Commands: run, compare, report, gpu-info, list-formats

Author: Jayant Sharma
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

from modelbench import __version__
from modelbench.models import BenchmarkConfig, BenchmarkResult, ModelFormat, PromptCategory


BANNER = r"""
  __  __           _      _ ____                  _
 |  \/  | ___   __| | ___| | __ )  ___ _ __   ___| |__
 | |\/| |/ _ \ / _` |/ _ \ |  _ \ / _ \ '_ \ / __| '_ \
 | |  | | (_) | (_| |  __/ | |_) |  __/ | | | (__| | | |
 |_|  |_|\___/ \__,_|\___|_|____/ \___|_| |_|\___|_| |_|

  Automated LLM Benchmarking on GPU v{version}
  By Jayant Sharma | https://github.com/jayantzexovo/ModelBench
"""


def setup_logging(verbose: bool = False) -> None:
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def cmd_run(args: argparse.Namespace) -> None:
    """Execute benchmark on a single model."""
    from modelbench.runner import BenchmarkRunner
    from modelbench.reporter import ReportGenerator

    categories = []
    if args.short:
        categories.append(PromptCategory.SHORT)
    if args.medium:
        categories.append(PromptCategory.MEDIUM)
    if args.long:
        categories.append(PromptCategory.LONG)
    if not categories:
        categories = [PromptCategory.SHORT, PromptCategory.MEDIUM, PromptCategory.LONG]

    model_format = None
    if args.format:
        model_format = ModelFormat(args.format)

    config = BenchmarkConfig(
        model_path=args.model,
        model_format=model_format,
        max_new_tokens=args.max_tokens,
        num_runs=args.runs,
        warmup_runs=args.warmup,
        prompt_categories=categories,
        gpu_device=args.gpu,
        dtype=args.dtype,
        gpu_profiling=not args.no_profile,
        profiling_interval_ms=args.profile_interval,
        temperature=args.temperature,
        context_length=args.context_length,
        output_dir=args.output,
    )

    print(BANNER.format(version=__version__))
    print(f"Model: {args.model}")
    print(f"Runs: {args.runs} (+{args.warmup} warmup)")
    print(f"Max tokens: {args.max_tokens}")
    print(f"Categories: {[c.value for c in categories]}")
    print("-" * 60)

    runner = BenchmarkRunner(config)
    result = runner.run()

    reporter = ReportGenerator(result)
    output_dir = args.output or "./benchmarks"
    paths = reporter.generate_all(output_dir)

    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)
    if result.throughput:
        print(f"  Generation Speed:  {result.throughput.generation_tokens_per_sec:.1f} tok/s")
        print(f"  Prompt Processing: {result.throughput.prompt_tokens_per_sec:.1f} tok/s")
        print(f"  Time to First Token: {result.throughput.time_to_first_token_ms:.1f} ms")
    print(f"  Peak VRAM:         {result.peak_vram_mb:.0f} MB")
    if result.latency:
        print(f"  Latency P50:       {result.latency.p50_ms:.2f} ms")
        print(f"  Latency P95:       {result.latency.p95_ms:.2f} ms")
        print(f"  Latency P99:       {result.latency.p99_ms:.2f} ms")
    print(f"  Total runs:        {len(result.runs)}")
    print(f"  Total time:        {result.total_benchmark_time_sec:.1f}s")
    print("-" * 60)
    print("Reports saved to:")
    for fmt, path in paths.items():
        print(f"  [{fmt.upper()}] {path}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(result.model_dump(), f, indent=2, default=str)
        print(f"\nRaw JSON output: {args.json_out}")


def cmd_compare(args: argparse.Namespace) -> None:
    """Compare multiple models."""
    from modelbench.runner import BenchmarkRunner
    from modelbench.reporter import ReportGenerator

    models = args.models
    if len(models) < 2:
        print("Error: Need at least 2 models for comparison")
        sys.exit(1)

    print(BANNER.format(version=__version__))
    print(f"Comparing {len(models)} models:")
    for m in models:
        print(f"  - {m}")
    print("-" * 60)

    results: List[BenchmarkResult] = []
    for model_path in models:
        print(f"\n>>> Benchmarking: {model_path}")
        config = BenchmarkConfig(
            model_path=model_path,
            max_new_tokens=args.max_tokens,
            num_runs=args.runs,
            warmup_runs=args.warmup,
            gpu_device=args.gpu,
            dtype=args.dtype,
            gpu_profiling=not args.no_profile,
        )
        runner = BenchmarkRunner(config)
        try:
            result = runner.run()
            results.append(result)
        except Exception as e:
            print(f"  FAILED: {e}")

    if len(results) < 2:
        print("Error: Not enough successful benchmarks for comparison")
        sys.exit(1)

    output_dir = args.output or "./benchmarks"
    reporter = ReportGenerator(results[0], comparison_results=results[1:])
    comparison_path = reporter.generate_comparison_html(
        os.path.join(output_dir, "comparison_report.html")
    )

    comparison = BenchmarkRunner.compare_results(results)

    print("\n" + "=" * 60)
    print("COMPARISON RESULTS")
    print("=" * 60)
    header = f"{'Model':<30} {'Gen tok/s':>10} {'TTFT (ms)':>10} {'VRAM (MB)':>10}"
    print(header)
    print("-" * len(header))
    for r in results:
        name = (r.model_info.name if r.model_info else "N/A")[:28]
        gen = f"{r.throughput.generation_tokens_per_sec:.1f}" if r.throughput else "N/A"
        ttft = f"{r.throughput.time_to_first_token_ms:.1f}" if r.throughput else "N/A"
        vram = f"{r.peak_vram_mb:.0f}"
        print(f"{name:<30} {gen:>10} {ttft:>10} {vram:>10}")

    print(f"\nComparison report: {comparison_path}")


def cmd_report(args: argparse.Namespace) -> None:
    """Generate reports from a JSON result file."""
    from modelbench.reporter import ReportGenerator

    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    result = BenchmarkResult(**data)
    reporter = ReportGenerator(result)

    output_dir = args.output or "./benchmarks"
    formats = args.formats.split(",") if args.formats else ["html", "json", "markdown", "csv"]

    paths = {}
    for fmt in formats:
        fmt = fmt.strip().lower()
        model_name = result.model_info.name.replace("/", "_") if result.model_info else "benchmark"
        if fmt == "html":
            paths["html"] = reporter.to_html(os.path.join(output_dir, f"{model_name}_report.html"))
        elif fmt == "json":
            paths["json"] = reporter.to_json(os.path.join(output_dir, f"{model_name}_report.json"))
        elif fmt in ("md", "markdown"):
            paths["markdown"] = reporter.to_markdown(os.path.join(output_dir, f"{model_name}_report.md"))
        elif fmt == "csv":
            paths["csv"] = reporter.to_csv(os.path.join(output_dir, f"{model_name}_report.csv"))

    print("Reports generated:")
    for fmt, path in paths.items():
        print(f"  [{fmt.upper()}] {path}")


def cmd_gpu_info(args: argparse.Namespace) -> None:
    """Display GPU information."""
    from modelbench.profiler import GPUProfiler

    profiler = GPUProfiler(device_index=args.gpu)
    info = profiler.get_gpu_info()

    print(BANNER.format(version=__version__))
    print("GPU Information:")
    print("-" * 40)
    for key, value in info.items():
        label = key.replace("_", " ").title()
        print(f"  {label}: {value}")


def cmd_list_formats(args: argparse.Namespace) -> None:
    """List supported model formats."""
    print(BANNER.format(version=__version__))
    print("Supported Model Formats:")
    print("-" * 40)
    print("  huggingface  - HuggingFace Transformers (safetensors, pytorch)")
    print("  gguf         - GGUF format via llama-cpp-python")
    print("  gptq         - GPTQ quantized via auto-gptq")
    print("  awq          - AWQ quantized models")
    print()
    print("Auto-detection:")
    print("  - .gguf files -> GGUF format")
    print("  - 'gptq' in name -> GPTQ format")
    print("  - 'awq' in name -> AWQ format")
    print("  - Otherwise -> HuggingFace")


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="modelbench",
        description="ModelBench - Automated LLM Benchmarking on GPU",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"ModelBench {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")

    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    # run command
    run_parser = subparsers.add_parser("run", help="Benchmark a single model")
    run_parser.add_argument("model", help="Model path or HuggingFace ID")
    run_parser.add_argument("--format", choices=["huggingface", "gguf", "gptq", "awq"],
                           help="Force model format")
    run_parser.add_argument("--max-tokens", type=int, default=128, help="Max tokens to generate")
    run_parser.add_argument("--runs", type=int, default=5, help="Number of benchmark runs")
    run_parser.add_argument("--warmup", type=int, default=2, help="Number of warmup runs")
    run_parser.add_argument("--gpu", type=int, default=0, help="GPU device index")
    run_parser.add_argument("--dtype", default="auto", help="Data type")
    run_parser.add_argument("--short", action="store_true", help="Include short prompts")
    run_parser.add_argument("--medium", action="store_true", help="Include medium prompts")
    run_parser.add_argument("--long", action="store_true", help="Include long prompts")
    run_parser.add_argument("--no-profile", action="store_true", help="Disable GPU profiling")
    run_parser.add_argument("--profile-interval", type=int, default=100, help="Profile interval (ms)")
    run_parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    run_parser.add_argument("--context-length", type=int, default=2048, help="Max context length")
    run_parser.add_argument("--output", "-o", default="./benchmarks", help="Output directory")
    run_parser.add_argument("--json-out", help="Save raw JSON result to file")

    # compare command
    cmp_parser = subparsers.add_parser("compare", help="Compare multiple models")
    cmp_parser.add_argument("models", nargs="+", help="Model paths or HuggingFace IDs")
    cmp_parser.add_argument("--max-tokens", type=int, default=128)
    cmp_parser.add_argument("--runs", type=int, default=3)
    cmp_parser.add_argument("--warmup", type=int, default=1)
    cmp_parser.add_argument("--gpu", type=int, default=0)
    cmp_parser.add_argument("--dtype", default="auto")
    cmp_parser.add_argument("--no-profile", action="store_true")
    cmp_parser.add_argument("--output", "-o", default="./benchmarks")

    # report command
    rpt_parser = subparsers.add_parser("report", help="Generate reports from JSON")
    rpt_parser.add_argument("input", help="Input JSON result file")
    rpt_parser.add_argument("--formats", default="html,json,markdown,csv",
                           help="Comma-separated output formats")
    rpt_parser.add_argument("--output", "-o", default="./benchmarks")

    # gpu-info command
    gpu_parser = subparsers.add_parser("gpu-info", help="Display GPU information")
    gpu_parser.add_argument("--gpu", type=int, default=0, help="GPU device index")

    # list-formats command
    subparsers.add_parser("list-formats", help="List supported model formats")

    args = parser.parse_args()
    setup_logging(args.verbose if hasattr(args, "verbose") else False)

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    commands = {
        "run": cmd_run,
        "compare": cmd_compare,
        "report": cmd_report,
        "gpu-info": cmd_gpu_info,
        "list-formats": cmd_list_formats,
    }

    cmd_func = commands.get(args.command)
    if cmd_func:
        cmd_func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
