"""
Report Generator for ModelBench.
Generates HTML, JSON, Markdown, and CSV reports with inline SVG charts.

Author: Jayant Sharma
"""

from __future__ import annotations

import csv
import io
import json
import logging
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from modelbench import __version__
from modelbench.models import BenchmarkResult, RunResult

logger = logging.getLogger(__name__)

class ReportGenerator:
    """
    Generate benchmark reports in multiple formats.
    
    Supported formats:
        - HTML: Rich interactive report with inline SVG charts
        - JSON: Machine-readable complete data
        - Markdown: GitHub-friendly format
        - CSV: Spreadsheet-compatible
    
    Usage:
        >>> gen = ReportGenerator(result)
        >>> gen.to_html("report.html")
        >>> gen.to_json("report.json")
        >>> gen.to_markdown("report.md")
        >>> gen.to_csv("report.csv")
    """

    SVG_COLORS = ["#2563eb", "#7c3aed", "#059669", "#d97706", "#dc2626",
                  "#0891b2", "#be185d", "#65a30d", "#c2410c", "#4f46e5"]

    def __init__(self, result: BenchmarkResult, comparison_results: Optional[List[BenchmarkResult]] = None):
        self.result = result
        self.comparison_results = comparison_results or []

    def _generate_bar_chart_svg(
        self,
        labels: List[str],
        values: List[float],
        title: str = "",
        unit: str = "",
        width: int = 700,
        height: int = 300,
        colors: Optional[List[str]] = None,
    ) -> str:
        """Generate an inline SVG bar chart."""
        if not values:
            return ""

        colors = colors or self.SVG_COLORS
        max_val = max(values) if values else 1
        if max_val == 0:
            max_val = 1

        margin_left = 80
        margin_right = 20
        margin_top = 40
        margin_bottom = 60
        chart_w = width - margin_left - margin_right
        chart_h = height - margin_top - margin_bottom
        bar_gap = 10
        bar_width = max(20, (chart_w - bar_gap * (len(values) + 1)) / len(values))

        svg_parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'style="width:100%;max-width:{width}px;">'
        ]

        if title:
            svg_parts.append(
                f'<text x="{width/2}" y="20" text-anchor="middle" '
                f'fill="#e2e8f0" font-size="14" font-weight="600">{title}</text>'
            )

        num_gridlines = 5
        for i in range(num_gridlines + 1):
            y = margin_top + chart_h - (i / num_gridlines) * chart_h
            val = (i / num_gridlines) * max_val
            svg_parts.append(
                f'<line x1="{margin_left}" y1="{y}" x2="{width - margin_right}" y2="{y}" '
                f'stroke="#334155" stroke-width="1" stroke-dasharray="4,4"/>'
            )
            svg_parts.append(
                f'<text x="{margin_left - 8}" y="{y + 4}" text-anchor="end" '
                f'fill="#94a3b8" font-size="11">{val:.1f}</text>'
            )

        for i, (label, value) in enumerate(zip(labels, values)):
            x = margin_left + bar_gap + i * (bar_width + bar_gap)
            bar_h = (value / max_val) * chart_h
            y = margin_top + chart_h - bar_h
            color = colors[i % len(colors)]

            svg_parts.append(
                f'<rect x="{x}" y="{y}" width="{bar_width}" height="{bar_h}" '
                f'rx="4" fill="{color}" opacity="0.85">'
                f'<title>{label}: {value:.2f} {unit}</title></rect>'
            )

            svg_parts.append(
                f'<text x="{x + bar_width/2}" y="{y - 5}" text-anchor="middle" '
                f'fill="{color}" font-size="11" font-weight="600">{value:.1f}</text>'
            )

            display_label = label[:12] + "..." if len(label) > 15 else label
            svg_parts.append(
                f'<text x="{x + bar_width/2}" y="{margin_top + chart_h + 15}" '
                f'text-anchor="middle" fill="#94a3b8" font-size="10" '
                f'transform="rotate(-30, {x + bar_width/2}, {margin_top + chart_h + 15})">'
                f'{display_label}</text>'
            )

        if unit:
            svg_parts.append(
                f'<text x="{margin_left - 8}" y="{margin_top - 10}" text-anchor="end" '
                f'fill="#94a3b8" font-size="10">({unit})</text>'
            )

        svg_parts.append("</svg>")
        return "\n".join(svg_parts)

    def _generate_line_chart_svg(
        self,
        data_points: List[tuple],
        title: str = "",
        x_label: str = "",
        y_label: str = "",
        width: int = 700,
        height: int = 250,
        color: str = "#2563eb",
    ) -> str:
        """Generate an inline SVG line chart."""
        if not data_points or len(data_points) < 2:
            return ""

        margin_left = 70
        margin_right = 20
        margin_top = 35
        margin_bottom = 40
        chart_w = width - margin_left - margin_right
        chart_h = height - margin_top - margin_bottom

        x_vals = [p[0] for p in data_points]
        y_vals = [p[1] for p in data_points]
        x_min, x_max = min(x_vals), max(x_vals)
        y_min, y_max = min(y_vals), max(y_vals)

        if x_max == x_min:
            x_max = x_min + 1
        if y_max == y_min:
            y_max = y_min + 1

        y_min_display = y_min * 0.95
        y_max_display = y_max * 1.05

        def scale_x(val):
            return margin_left + ((val - x_min) / (x_max - x_min)) * chart_w

        def scale_y(val):
            return margin_top + chart_h - ((val - y_min_display) / (y_max_display - y_min_display)) * chart_h

        svg_parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'style="width:100%;max-width:{width}px;">'
        ]

        if title:
            svg_parts.append(
                f'<text x="{width/2}" y="18" text-anchor="middle" '
                f'fill="#e2e8f0" font-size="13" font-weight="600">{title}</text>'
            )

        for i in range(5):
            y_val = y_min_display + (i / 4) * (y_max_display - y_min_display)
            y_pos = scale_y(y_val)
            svg_parts.append(
                f'<line x1="{margin_left}" y1="{y_pos}" x2="{width-margin_right}" y2="{y_pos}" '
                f'stroke="#334155" stroke-width="1" stroke-dasharray="3,3"/>'
            )
            svg_parts.append(
                f'<text x="{margin_left-5}" y="{y_pos+4}" text-anchor="end" '
                f'fill="#94a3b8" font-size="10">{y_val:.0f}</text>'
            )

        points_str = " ".join(f"{scale_x(x)},{scale_y(y)}" for x, y in data_points)

        fill_points = points_str + f" {scale_x(x_vals[-1])},{margin_top + chart_h} {scale_x(x_vals[0])},{margin_top + chart_h}"
        svg_parts.append(
            f'<polygon points="{fill_points}" fill="{color}" opacity="0.1"/>'
        )
        svg_parts.append(
            f'<polyline points="{points_str}" fill="none" stroke="{color}" '
            f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
        )

        if x_label:
            svg_parts.append(
                f'<text x="{width/2}" y="{height-5}" text-anchor="middle" '
                f'fill="#94a3b8" font-size="10">{x_label}</text>'
            )
        if y_label:
            svg_parts.append(
                f'<text x="15" y="{height/2}" text-anchor="middle" '
                f'fill="#94a3b8" font-size="10" '
                f'transform="rotate(-90, 15, {height/2})">{y_label}</text>'
            )

        svg_parts.append("</svg>")
        return "\n".join(svg_parts)

    def _generate_latency_chart(self) -> str:
        """Generate latency percentiles bar chart."""
        if not self.result.latency:
            return ""
        lat = self.result.latency
        labels = ["P50", "P95", "P99", "P99.9", "Mean"]
        values = [lat.p50_ms, lat.p95_ms, lat.p99_ms, lat.p999_ms, lat.mean_ms]
        return self._generate_bar_chart_svg(
            labels, values, title="Latency Percentiles", unit="ms"
        )

    def _generate_vram_chart(self) -> str:
        """Generate VRAM timeline chart."""
        if not self.result.gpu_snapshots:
            return ""
        start_t = self.result.gpu_snapshots[0].timestamp
        points = [
            (round(s.timestamp - start_t, 2), s.vram_used_mb)
            for s in self.result.gpu_snapshots
        ]
        step = max(1, len(points) // 200)
        points = points[::step]
        return self._generate_line_chart_svg(
            points, title="VRAM Usage Over Time",
            x_label="Time (seconds)", y_label="VRAM (MB)", color="#7c3aed"
        )

    def to_json(self, output_path: str) -> str:
        """Generate JSON report."""
        data = self.result.model_dump()
        data["_meta"] = {
            "generator": f"ModelBench v{__version__}",
            "author": "Jayant Sharma",
            "url": "https://github.com/jayantzexovo/ModelBench",
            "generated_at": datetime.now().isoformat(),
        }
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)
        logger.info(f"JSON report saved to: {output_path}")
        return output_path

    def to_markdown(self, output_path: str) -> str:
        """Generate Markdown report."""
        r = self.result
        mi = r.model_info
        lat = r.latency
        tp = r.throughput

        lines = [
            f"# ModelBench Report: {mi.name if mi else 'Unknown'}",
            "",
            f"**Date:** {r.timestamp}",
            f"**Format:** {mi.format if mi else 'N/A'}",
        ]
        if mi and mi.parameters_billion:
            lines.append(f"**Parameters:** {mi.parameters_billion}B")
        if mi and mi.quantization:
            lines.append(f"**Quantization:** {mi.quantization}")
        lines.append("")

        lines.append("## Key Metrics")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        if tp:
            lines.append(f"| Generation Speed | {tp.generation_tokens_per_sec:.1f} tok/s |")
            lines.append(f"| Prompt Processing | {tp.prompt_tokens_per_sec:.1f} tok/s |")
            lines.append(f"| Time to First Token | {tp.time_to_first_token_ms:.1f} ms |")
        lines.append(f"| Peak VRAM | {r.peak_vram_mb:.0f} MB |")
        lines.append(f"| Total Runs | {len(r.runs)} |")
        lines.append(f"| Total Time | {r.total_benchmark_time_sec:.1f}s |")
        lines.append("")

        if lat:
            lines.append("## Latency Percentiles")
            lines.append("")
            lines.append("| Percentile | Latency (ms) |")
            lines.append("|------------|-------------|")
            lines.append(f"| P50 | {lat.p50_ms:.2f} |")
            lines.append(f"| P95 | {lat.p95_ms:.2f} |")
            lines.append(f"| P99 | {lat.p99_ms:.2f} |")
            lines.append(f"| P99.9 | {lat.p999_ms:.2f} |")
            lines.append(f"| Mean | {lat.mean_ms:.2f} |")
            lines.append(f"| Std Dev | {lat.std_dev_ms:.2f} |")
            lines.append("")

        if r.runs:
            lines.append("## Run Details")
            lines.append("")
            lines.append("| # | Category | Prompt Tok | Gen Tok | tok/s | TTFT (ms) | VRAM (MB) |")
            lines.append("|---|----------|-----------|---------|-------|-----------|-----------|")
            for run in r.runs:
                lines.append(
                    f"| {run.run_id} | {run.prompt_category} | {run.prompt_tokens} | "
                    f"{run.generated_tokens} | {run.tokens_per_second:.1f} | "
                    f"{run.time_to_first_token_sec*1000:.1f} | {run.peak_vram_mb:.0f} |"
                )
            lines.append("")

        lines.append("---")
        lines.append(
            "*Generated by [ModelBench](https://github.com/jayantzexovo/ModelBench) "
            "by Jayant Sharma*"
        )

        content = "\n".join(lines)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(content)
        logger.info(f"Markdown report saved to: {output_path}")
        return output_path

    def to_csv(self, output_path: str) -> str:
        """Generate CSV report with run details."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "run_id", "prompt_category", "prompt_tokens", "generated_tokens",
                "total_time_sec", "prompt_processing_time_sec", "generation_time_sec",
                "time_to_first_token_sec", "tokens_per_second",
                "prompt_tokens_per_second", "peak_vram_mb",
            ])
            for run in self.result.runs:
                writer.writerow([
                    run.run_id, run.prompt_category, run.prompt_tokens,
                    run.generated_tokens, run.total_time_sec,
                    run.prompt_processing_time_sec, run.generation_time_sec,
                    run.time_to_first_token_sec, run.tokens_per_second,
                    run.prompt_tokens_per_second, run.peak_vram_mb,
                ])
        logger.info(f"CSV report saved to: {output_path}")
        return output_path

