"""
GPU Profiler for ModelBench.
Detailed GPU monitoring: VRAM timeline, utilization, temperature,
power draw, memory bandwidth, CUDA kernel timing.

Author: Jayant Sharma
"""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Tuple

from modelbench.models import GPUSnapshot

logger = logging.getLogger(__name__)


class GPUProfilerError(Exception):
    """Raised when GPU profiling fails."""
    pass


class GPUProfiler:
    """
    Real-time GPU profiler with configurable sampling interval.
    
    Collects VRAM usage, GPU utilization, temperature, power draw,
    memory bandwidth, and clock speeds at regular intervals during
    model inference.
    
    Usage:
        >>> profiler = GPUProfiler(device_index=0, interval_ms=100)
        >>> profiler.start()
        >>> # ... run inference ...
        >>> profiler.stop()
        >>> snapshots = profiler.get_snapshots()
        >>> summary = profiler.get_summary()
    """

    def __init__(
        self,
        device_index: int = 0,
        interval_ms: int = 100,
        enable_cuda_events: bool = True,
    ):
        self.device_index = device_index
        self.interval_ms = max(10, interval_ms)
        self.enable_cuda_events = enable_cuda_events
        self._snapshots: List[GPUSnapshot] = []
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._nvml_handle = None
        self._nvml_initialized = False
        self._cuda_events: List[Dict[str, Any]] = []
        self._start_time: float = 0.0
        self._stop_time: float = 0.0

    def _init_nvml(self) -> bool:
        """Initialize NVIDIA Management Library."""
        try:
            import pynvml
            pynvml.nvmlInit()
            device_count = pynvml.nvmlDeviceGetCount()
            if self.device_index >= device_count:
                logger.error(
                    f"GPU device {self.device_index} not found. "
                    f"Available devices: {device_count}"
                )
                return False
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._nvml_initialized = True
            gpu_name = pynvml.nvmlDeviceGetName(self._nvml_handle)
            if isinstance(gpu_name, bytes):
                gpu_name = gpu_name.decode("utf-8")
            logger.info(f"GPU Profiler initialized: {gpu_name} (device {self.device_index})")
            return True
        except ImportError:
            logger.warning("pynvml not installed. GPU profiling will use torch.cuda fallback.")
            return False
        except Exception as e:
            logger.warning(f"Failed to initialize NVML: {e}. Using torch.cuda fallback.")
            return False

    def _shutdown_nvml(self) -> None:
        """Shutdown NVML."""
        if self._nvml_initialized:
            try:
                import pynvml
                pynvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml_initialized = False

    def _take_snapshot_nvml(self) -> Optional[GPUSnapshot]:
        """Take a GPU snapshot using NVML."""
        try:
            import pynvml

            mem_info = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
            util_rates = pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle)

            try:
                temp = pynvml.nvmlDeviceGetTemperature(
                    self._nvml_handle, pynvml.NVML_TEMPERATURE_GPU
                )
            except Exception:
                temp = 0.0

            try:
                power = pynvml.nvmlDeviceGetPowerUsage(self._nvml_handle) / 1000.0
            except Exception:
                power = 0.0

            try:
                power_limit = pynvml.nvmlDeviceGetEnforcedPowerLimit(self._nvml_handle) / 1000.0
            except Exception:
                power_limit = 0.0

            try:
                clock_sm = pynvml.nvmlDeviceGetClockInfo(self._nvml_handle, pynvml.NVML_CLOCK_SM)
            except Exception:
                clock_sm = None

            try:
                clock_mem = pynvml.nvmlDeviceGetClockInfo(self._nvml_handle, pynvml.NVML_CLOCK_MEM)
            except Exception:
                clock_mem = None

            memory_bw_pct = float(util_rates.memory) if hasattr(util_rates, "memory") else None

            return GPUSnapshot(
                timestamp=time.time(),
                gpu_utilization_pct=float(util_rates.gpu),
                vram_used_mb=mem_info.used / (1024 ** 2),
                vram_total_mb=mem_info.total / (1024 ** 2),
                temperature_c=float(temp),
                power_draw_w=float(power),
                power_limit_w=float(power_limit),
                memory_bandwidth_pct=memory_bw_pct,
                clock_speed_mhz=clock_sm,
                memory_clock_mhz=clock_mem,
            )
        except Exception as e:
            logger.debug(f"NVML snapshot failed: {e}")
            return None

    def _take_snapshot_torch(self) -> Optional[GPUSnapshot]:
        """Take a GPU snapshot using torch.cuda (fallback)."""
        try:
            import torch

            if not torch.cuda.is_available():
                return None

            mem_allocated = torch.cuda.memory_allocated(self.device_index) / (1024 ** 2)
            mem_reserved = torch.cuda.memory_reserved(self.device_index) / (1024 ** 2)
            props = torch.cuda.get_device_properties(self.device_index)
            total_mem_bytes = getattr(props, "total_memory", getattr(props, "total_mem", 0))
            total_mem = total_mem_bytes / (1024 ** 2)

            return GPUSnapshot(
                timestamp=time.time(),
                gpu_utilization_pct=0.0,
                vram_used_mb=mem_allocated,
                vram_total_mb=total_mem,
                temperature_c=0.0,
                power_draw_w=0.0,
                power_limit_w=0.0,
                memory_bandwidth_pct=None,
                clock_speed_mhz=None,
                memory_clock_mhz=None,
            )
        except Exception as e:
            logger.debug(f"Torch snapshot failed: {e}")
            return None

    def _take_snapshot(self) -> Optional[GPUSnapshot]:
        """Take a GPU snapshot using the best available method."""
        if self._nvml_initialized:
            snapshot = self._take_snapshot_nvml()
            if snapshot is not None:
                return snapshot
        return self._take_snapshot_torch()

    def _profiling_loop(self) -> None:
        """Main profiling loop running in a background thread."""
        interval_sec = self.interval_ms / 1000.0

        while self._running:
            snapshot = self._take_snapshot()
            if snapshot is not None:
                with self._lock:
                    self._snapshots.append(snapshot)
            time.sleep(interval_sec)

    def start(self) -> None:
        """Start GPU profiling in a background thread."""
        if self._running:
            logger.warning("Profiler is already running")
            return

        self._init_nvml()
        self._snapshots.clear()
        self._cuda_events.clear()
        self._running = True
        self._start_time = time.time()

        self._thread = threading.Thread(
            target=self._profiling_loop,
            name="gpu-profiler",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            f"GPU profiling started (interval={self.interval_ms}ms, device={self.device_index})"
        )

    def stop(self) -> None:
        """Stop GPU profiling."""
        if not self._running:
            return

        self._running = False
        self._stop_time = time.time()

        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

        self._shutdown_nvml()
        logger.info(
            f"GPU profiling stopped. Collected {len(self._snapshots)} snapshots "
            f"over {self._stop_time - self._start_time:.2f}s"
        )

    def get_snapshots(self) -> List[GPUSnapshot]:
        """Get all collected GPU snapshots."""
        with self._lock:
            return list(self._snapshots)

    def get_summary(self) -> Dict[str, Any]:
        """
        Get a summary of GPU profiling data.
        
        Returns dict with:
            - peak_vram_mb: Maximum VRAM usage
            - avg_vram_mb: Average VRAM usage
            - avg_gpu_util_pct: Average GPU utilization
            - max_gpu_util_pct: Maximum GPU utilization
            - avg_temperature_c: Average temperature
            - max_temperature_c: Maximum temperature
            - avg_power_w: Average power draw
            - max_power_w: Maximum power draw
            - duration_sec: Profiling duration
            - num_snapshots: Number of snapshots collected
            - vram_timeline: List of (timestamp, vram_mb) tuples
        """
        with self._lock:
            snapshots = list(self._snapshots)

        return self.summarize_snapshots(
            snapshots,
            duration_sec=max(0.0, self._stop_time - self._start_time),
        )

    @staticmethod
    def summarize_snapshots(
        snapshots: List[GPUSnapshot],
        duration_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compute summary metrics from a list of GPU snapshots."""
        if not snapshots:
            return {
                "peak_vram_mb": 0.0,
                "avg_vram_mb": 0.0,
                "avg_gpu_util_pct": 0.0,
                "max_gpu_util_pct": 0.0,
                "avg_temperature_c": 0.0,
                "max_temperature_c": 0.0,
                "avg_power_w": 0.0,
                "max_power_w": 0.0,
                "duration_sec": 0.0,
                "num_snapshots": 0,
                "vram_timeline": [],
            }

        vram_values = [s.vram_used_mb for s in snapshots]
        gpu_utils = [s.gpu_utilization_pct for s in snapshots]
        temps = [s.temperature_c for s in snapshots]
        powers = [s.power_draw_w for s in snapshots]
        timestamps = [s.timestamp for s in snapshots]

        start_t = timestamps[0] if timestamps else 0
        vram_timeline = [
            (round(t - start_t, 3), round(v, 1))
            for t, v in zip(timestamps, vram_values)
        ]

        computed_duration = (
            duration_sec
            if duration_sec is not None
            else (timestamps[-1] - timestamps[0] if len(timestamps) >= 2 else 0.0)
        )

        return {
            "peak_vram_mb": round(max(vram_values), 2),
            "avg_vram_mb": round(sum(vram_values) / len(vram_values), 2),
            "min_vram_mb": round(min(vram_values), 2),
            "avg_gpu_util_pct": round(sum(gpu_utils) / len(gpu_utils), 1),
            "max_gpu_util_pct": round(max(gpu_utils), 1),
            "min_gpu_util_pct": round(min(gpu_utils), 1),
            "avg_temperature_c": round(sum(temps) / len(temps), 1),
            "max_temperature_c": round(max(temps), 1),
            "avg_power_w": round(sum(powers) / len(powers), 1),
            "max_power_w": round(max(powers), 1),
            "duration_sec": round(computed_duration, 2),
            "num_snapshots": len(snapshots),
            "vram_timeline": vram_timeline,
        }

    def get_vram_timeline(self) -> List[Tuple[float, float]]:
        """Get VRAM usage timeline as (elapsed_sec, vram_mb) pairs."""
        with self._lock:
            snapshots = list(self._snapshots)

        if not snapshots:
            return []

        start_t = snapshots[0].timestamp
        return [
            (round(s.timestamp - start_t, 3), round(s.vram_used_mb, 1))
            for s in snapshots
        ]

    def get_gpu_info(self) -> Dict[str, Any]:
        """Get static GPU information."""
        info: Dict[str, Any] = {
            "device_index": self.device_index,
            "name": "Unknown",
            "total_vram_mb": 0,
            "driver_version": "Unknown",
            "cuda_version": "Unknown",
            "compute_capability": "Unknown",
        }

        try:
            import torch
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(self.device_index)
                total_mem_bytes = getattr(props, "total_memory", getattr(props, "total_mem", 0))
                info["name"] = props.name
                info["total_vram_mb"] = round(total_mem_bytes / (1024 ** 2), 0)
                info["compute_capability"] = f"{props.major}.{props.minor}"
                info["multi_processor_count"] = props.multi_processor_count
                info["cuda_version"] = torch.version.cuda or "N/A"
                info["pytorch_version"] = torch.__version__
        except Exception as e:
            logger.debug(f"torch GPU info failed: {e}")

        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            info["name"] = name
            info["driver_version"] = pynvml.nvmlSystemGetDriverVersion()
            if isinstance(info["driver_version"], bytes):
                info["driver_version"] = info["driver_version"].decode("utf-8")

            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            info["total_vram_mb"] = round(mem.total / (1024 ** 2), 0)

            try:
                info["pcie_gen"] = pynvml.nvmlDeviceGetCurrPcieLinkGeneration(handle)
                info["pcie_width"] = pynvml.nvmlDeviceGetCurrPcieLinkWidth(handle)
            except Exception:
                pass

            try:
                info["power_limit_w"] = round(
                    pynvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000.0, 1
                )
            except Exception:
                pass

            pynvml.nvmlShutdown()
        except Exception as e:
            logger.debug(f"NVML GPU info failed: {e}")

        return info

    def record_cuda_event(self, name: str) -> Optional[Any]:
        """Record a named CUDA event for kernel timing."""
        if not self.enable_cuda_events:
            return None
        try:
            import torch
            if not torch.cuda.is_available():
                return None
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            entry = {"name": name, "event": event, "wall_time": time.time()}
            self._cuda_events.append(entry)
            return event
        except Exception as e:
            logger.debug(f"Failed to record CUDA event: {e}")
            return None

    def get_cuda_timings(self) -> List[Dict[str, Any]]:
        """
        Get timings between consecutive CUDA events.
        
        Returns list of dicts with 'from', 'to', 'elapsed_ms' keys.
        """
        if len(self._cuda_events) < 2:
            return []

        try:
            import torch
            torch.cuda.synchronize()
        except Exception:
            pass

        timings = []
        for i in range(len(self._cuda_events) - 1):
            ev_from = self._cuda_events[i]
            ev_to = self._cuda_events[i + 1]
            try:
                elapsed_ms = ev_from["event"].elapsed_time(ev_to["event"])
                timings.append({
                    "from": ev_from["name"],
                    "to": ev_to["name"],
                    "elapsed_ms": round(elapsed_ms, 3),
                    "wall_elapsed_ms": round(
                        (ev_to["wall_time"] - ev_from["wall_time"]) * 1000, 3
                    ),
                })
            except Exception as e:
                logger.debug(f"Failed to compute CUDA timing: {e}")
                timings.append({
                    "from": ev_from["name"],
                    "to": ev_to["name"],
                    "elapsed_ms": None,
                    "wall_elapsed_ms": round(
                        (ev_to["wall_time"] - ev_from["wall_time"]) * 1000, 3
                    ),
                })

        return timings

    def __enter__(self) -> "GPUProfiler":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

    def reset(self) -> None:
        """Reset profiler state."""
        self.stop()
        with self._lock:
            self._snapshots.clear()
        self._cuda_events.clear()
        self._start_time = 0.0
        self._stop_time = 0.0
