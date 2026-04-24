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

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ModelBench Report - {{ model_name }}</title>
<style>
:root { --primary: #2563eb; --secondary: #7c3aed; --success: #059669;
        --warning: #d97706; --danger: #dc2626; --bg: #0f172a;
        --card-bg: #1e293b; --text: #e2e8f0; --text-muted: #94a3b8; }
* { margin: 0; padding: 0; box-sizing: border-box; }
body { font-family: 'Inter', -apple-system, sans-serif; background: var(--bg);
       color: var(--text); line-height: 1.6; padding: 2rem; }
.container { max-width: 1200px; margin: 0 auto; }
h1 { font-size: 2rem; background: linear-gradient(135deg, var(--primary), var(--secondary));
     -webkit-background-clip: text; -webkit-text-fill-color: transparent;
     margin-bottom: 0.5rem; }
h2 { font-size: 1.4rem; color: var(--primary); margin: 2rem 0 1rem; border-bottom: 2px solid var(--primary);
     padding-bottom: 0.5rem; }
h3 { font-size: 1.1rem; color: var(--text-muted); margin: 1rem 0 0.5rem; }
.header { text-align: center; margin-bottom: 3rem; }
.subtitle { color: var(--text-muted); font-size: 0.9rem; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 1.5rem; margin: 1.5rem 0; }
.card { background: var(--card-bg); border-radius: 12px; padding: 1.5rem; border: 1px solid rgba(255,255,255,0.05); }
.card-value { font-size: 2rem; font-weight: 700; color: var(--primary); }
.card-label { font-size: 0.85rem; color: var(--text-muted); margin-top: 0.25rem; }
.card-unit { font-size: 0.8rem; color: var(--text-muted); }
table { width: 100%; border-collapse: collapse; margin: 1rem 0; }
th, td { padding: 0.75rem 1rem; text-align: left; border-bottom: 1px solid rgba(255,255,255,0.05); }
th { color: var(--primary); font-weight: 600; font-size: 0.85rem; text-transform: uppercase; }
td { font-family: 'JetBrains Mono', monospace; font-size: 0.9rem; }
tr:hover { background: rgba(37,99,235,0.05); }
.chart-container { background: var(--card-bg); border-radius: 12px; padding: 1.5rem; margin: 1.5rem 0;
                   border: 1px solid rgba(255,255,255,0.05); }
.footer { text-align: center; margin-top: 3rem; padding-top: 1.5rem;
          border-top: 1px solid rgba(255,255,255,0.1); color: var(--text-muted); font-size: 0.8rem; }
.footer a { color: var(--primary); text-decoration: none; }
.badge { display: inline-block; padding: 0.25rem 0.75rem; border-radius: 20px; font-size: 0.8rem;
         font-weight: 600; margin-right: 0.5rem; }
.badge-blue { background: rgba(37,99,235,0.2); color: #60a5fa; }
.badge-green { background: rgba(5,150,105,0.2); color: #34d399; }
.badge-purple { background: rgba(124,58,237,0.2); color: #a78bfa; }
.compare-bar { height: 24px; border-radius: 4px; transition: width 0.5s; }
</style>
</head>
<body>
<div class="container">
<div class="header">
<h1>ModelBench Report</h1>
<p class="subtitle">{{ model_name }} &mdash; {{ timestamp }}</p>
<p style="margin-top:0.5rem;">
<span class="badge badge-blue">{{ model_format }}</span>
{% if model_params %}<span class="badge badge-purple">{{ model_params }}B params</span>{% endif %}
{% if model_quant %}<span class="badge badge-green">{{ model_quant }}</span>{% endif %}
</p>
</div>

<h2>Key Metrics</h2>
<div class="grid">
<div class="card">
    <div class="card-value">{{ gen_speed }}<span class="card-unit"> tok/s</span></div>
    <div class="card-label">Generation Speed</div>
</div>
<div class="card">
    <div class="card-value">{{ prompt_speed }}<span class="card-unit"> tok/s</span></div>
    <div class="card-label">Prompt Processing</div>
</div>
<div class="card">
    <div class="card-value">{{ ttft }}<span class="card-unit"> ms</span></div>
    <div class="card-label">Time to First Token</div>
</div>
<div class="card">
    <div class="card-value">{{ peak_vram }}<span class="card-unit"> MB</span></div>
    <div class="card-label">Peak VRAM Usage</div>
</div>
</div>

<h2>Latency Percentiles</h2>
<div class="chart-container">
{{ latency_chart }}
</div>
<table>
<tr><th>Metric</th><th>Value (ms)</th></tr>
<tr><td>P50 (Median)</td><td>{{ p50 }}</td></tr>
<tr><td>P95</td><td>{{ p95 }}</td></tr>
<tr><td>P99</td><td>{{ p99 }}</td></tr>
<tr><td>P99.9</td><td>{{ p999 }}</td></tr>
<tr><td>Min</td><td>{{ lat_min }}</td></tr>
<tr><td>Max</td><td>{{ lat_max }}</td></tr>
<tr><td>Std Dev</td><td>{{ lat_std }}</td></tr>
</table>

<h2>Run Details</h2>
<table>
<tr><th>#</th><th>Category</th><th>Prompt Tok</th><th>Gen Tok</th>
    <th>Gen tok/s</th><th>TTFT (ms)</th><th>Total (s)</th><th>VRAM (MB)</th></tr>
{% for run in runs %}
<tr>
<td>{{ run.run_id }}</td><td>{{ run.prompt_category }}</td>
<td>{{ run.prompt_tokens }}</td><td>{{ run.generated_tokens }}</td>
<td>{{ run.tokens_per_second }}</td><td>{{ "%.1f"|format(run.time_to_first_token_sec * 1000) }}</td>
<td>{{ run.total_time_sec }}</td><td>{{ run.peak_vram_mb }}</td>
</tr>
{% endfor %}
</table>

{% if gpu_summary %}
<h2>GPU Profile</h2>
<div class="grid">
<div class="card">
    <div class="card-value">{{ gpu_summary.peak_vram_mb }}<span class="card-unit"> MB</span></div>
    <div class="card-label">Peak VRAM</div>
</div>
<div class="card">
    <div class="card-value">{{ gpu_summary.avg_gpu_util_pct }}<span class="card-unit">%</span></div>
    <div class="card-label">Avg GPU Utilization</div>
</div>
<div class="card">
    <div class="card-value">{{ gpu_summary.max_temperature_c }}<span class="card-unit">°C</span></div>
    <div class="card-label">Max Temperature</div>
</div>
<div class="card">
    <div class="card-value">{{ gpu_summary.max_power_w }}<span class="card-unit"> W</span></div>
    <div class="card-label">Max Power Draw</div>
</div>
</div>
{% if vram_chart %}
<div class="chart-container">
<h3>VRAM Timeline</h3>
{{ vram_chart }}
</div>
{% endif %}
{% endif %}

{% if system_info %}
<h2>System Information</h2>
<table>
{% for key, value in system_info.items() %}
<tr><td>{{ key }}</td><td>{{ value }}</td></tr>
{% endfor %}
</table>
{% endif %}

<div class="footer">
<p>Generated by <strong>ModelBench v{{ version }}</strong> by
<a href="https://github.com/jayantzexovo/ModelBench">Jayant Sharma</a></p>
</div>
</div>
</body>
</html>"""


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

    def to_html(self, output_path: str) -> str:
        """Generate HTML report."""
        try:
            from jinja2 import Template
        except ImportError:
            return self._to_html_fallback(output_path)

        r = self.result
        mi = r.model_info
        lat = r.latency
        tp = r.throughput

        gpu_summary = None
        if r.gpu_snapshots:
            from modelbench.profiler import GPUProfiler
            gpu_summary = GPUProfiler.summarize_snapshots(r.gpu_snapshots)

        template = Template(HTML_TEMPLATE)
        html = template.render(
            version=__version__,
            model_name=mi.name if mi else "Unknown",
            model_format=mi.format if mi else "unknown",
            model_params=mi.parameters_billion if mi else None,
            model_quant=mi.quantization if mi else None,
            timestamp=r.timestamp,
            gen_speed=f"{tp.generation_tokens_per_sec:.1f}" if tp else "N/A",
            prompt_speed=f"{tp.prompt_tokens_per_sec:.1f}" if tp else "N/A",
            ttft=f"{tp.time_to_first_token_ms:.1f}" if tp else "N/A",
            peak_vram=f"{r.peak_vram_mb:.0f}",
            p50=f"{lat.p50_ms:.2f}" if lat else "N/A",
            p95=f"{lat.p95_ms:.2f}" if lat else "N/A",
            p99=f"{lat.p99_ms:.2f}" if lat else "N/A",
            p999=f"{lat.p999_ms:.2f}" if lat else "N/A",
            lat_min=f"{lat.min_ms:.2f}" if lat else "N/A",
            lat_max=f"{lat.max_ms:.2f}" if lat else "N/A",
            lat_std=f"{lat.std_dev_ms:.2f}" if lat else "N/A",
            latency_chart=self._generate_latency_chart(),
            vram_chart=self._generate_vram_chart(),
            runs=r.runs,
            gpu_summary=gpu_summary,
            system_info=r.system_info,
        )

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html)

        logger.info(f"HTML report saved to: {output_path}")
        return output_path

    def _to_html_fallback(self, output_path: str) -> str:
        """Simple HTML report without Jinja2."""
        r = self.result
        html = f"<html><body><h1>ModelBench Report: {r.model_info.name if r.model_info else 'N/A'}</h1>"
        if r.throughput:
            html += f"<p>Generation: {r.throughput.generation_tokens_per_sec:.1f} tok/s</p>"
            html += f"<p>TTFT: {r.throughput.time_to_first_token_ms:.1f} ms</p>"
        html += f"<p>Peak VRAM: {r.peak_vram_mb:.0f} MB</p>"
        html += "</body></html>"
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(html)
        return output_path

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

    def generate_comparison_html(self, output_path: str) -> str:
        """Generate a comparison report for multiple models."""
        all_results = [self.result] + self.comparison_results
        if len(all_results) < 2:
            logger.warning("Need at least 2 results for comparison")
            return self.to_html(output_path)

        model_names = [r.model_info.name if r.model_info else f"Model_{i}" for i, r in enumerate(all_results)]
        gen_speeds = [r.throughput.generation_tokens_per_sec if r.throughput else 0 for r in all_results]
        ttfts = [r.throughput.time_to_first_token_ms if r.throughput else 0 for r in all_results]
        vrams = [r.peak_vram_mb for r in all_results]

        gen_chart = self._generate_bar_chart_svg(
            model_names, gen_speeds, title="Generation Speed Comparison", unit="tok/s"
        )
        ttft_chart = self._generate_bar_chart_svg(
            model_names, ttfts, title="Time to First Token Comparison", unit="ms",
            colors=["#059669", "#7c3aed", "#d97706", "#dc2626", "#2563eb"]
        )
        vram_chart = self._generate_bar_chart_svg(
            model_names, vrams, title="Peak VRAM Comparison", unit="MB",
            colors=["#7c3aed", "#059669", "#d97706", "#dc2626", "#2563eb"]
        )

        html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<title>ModelBench Comparison</title>
<style>
body {{ font-family: sans-serif; background: #0f172a; color: #e2e8f0; padding: 2rem; }}
.container {{ max-width: 1000px; margin: 0 auto; }}
h1 {{ color: #2563eb; }} h2 {{ color: #7c3aed; margin-top: 2rem; }}
.chart {{ background: #1e293b; border-radius: 12px; padding: 1.5rem; margin: 1rem 0; }}
table {{ width: 100%; border-collapse: collapse; }}
th, td {{ padding: 0.5rem 1rem; border-bottom: 1px solid #334155; text-align: left; }}
th {{ color: #2563eb; }}
.footer {{ text-align: center; margin-top: 2rem; color: #94a3b8; font-size: 0.8rem; }}
.footer a {{ color: #2563eb; }}
</style></head><body>
<div class="container">
<h1>ModelBench - Model Comparison</h1>
<p>Comparing {len(all_results)} models</p>

<h2>Generation Speed</h2>
<div class="chart">{gen_chart}</div>

<h2>Time to First Token</h2>
<div class="chart">{ttft_chart}</div>

<h2>VRAM Usage</h2>
<div class="chart">{vram_chart}</div>

<h2>Detailed Comparison</h2>
<table>
<tr><th>Model</th><th>Gen tok/s</th><th>Prompt tok/s</th><th>TTFT (ms)</th>
    <th>P95 (ms)</th><th>P99 (ms)</th><th>Peak VRAM (MB)</th></tr>"""

        for r in all_results:
            name = r.model_info.name if r.model_info else "N/A"
            gen = f"{r.throughput.generation_tokens_per_sec:.1f}" if r.throughput else "N/A"
            prompt = f"{r.throughput.prompt_tokens_per_sec:.1f}" if r.throughput else "N/A"
            ttft = f"{r.throughput.time_to_first_token_ms:.1f}" if r.throughput else "N/A"
            p95 = f"{r.latency.p95_ms:.2f}" if r.latency else "N/A"
            p99 = f"{r.latency.p99_ms:.2f}" if r.latency else "N/A"
            html += f"\n<tr><td>{name}</td><td>{gen}</td><td>{prompt}</td><td>{ttft}</td><td>{p95}</td><td>{p99}</td><td>{r.peak_vram_mb:.0f}</td></tr>"

        html += """
</table>
<div class="footer">
<p>Generated by <a href="https://github.com/jayantzexovo/ModelBench">ModelBench</a>
by Jayant Sharma</p>
</div></div></body></html>"""

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html)
        logger.info(f"Comparison HTML report saved to: {output_path}")
        return output_path

    def generate_all(self, output_dir: str) -> Dict[str, str]:
        """Generate all report formats."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        model_name = "benchmark"
        if self.result.model_info:
            model_name = self.result.model_info.name.replace("/", "_").replace(" ", "_")

        paths = {}
        paths["html"] = self.to_html(os.path.join(output_dir, f"{model_name}_report.html"))
        paths["json"] = self.to_json(os.path.join(output_dir, f"{model_name}_report.json"))
        paths["markdown"] = self.to_markdown(os.path.join(output_dir, f"{model_name}_report.md"))
        paths["csv"] = self.to_csv(os.path.join(output_dir, f"{model_name}_report.csv"))

        if self.comparison_results:
            paths["comparison"] = self.generate_comparison_html(
                os.path.join(output_dir, "comparison_report.html")
            )

        logger.info(f"All reports generated in: {output_dir}")
        return paths
