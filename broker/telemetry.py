from __future__ import annotations

from typing import Any, Dict


def get_nvml_metrics() -> Dict[str, Any]:
    """Return physical GPU stats via NVML. Falls back gracefully if unavailable."""
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        power_mw = pynvml.nvmlDeviceGetPowerUsage(handle)
        name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode()

        return {
            "device_name": name,
            "gpu_utilization_pct": util.gpu,
            "memory_utilization_pct": util.memory,
            "memory_used_mb": mem.used // (1024 * 1024),
            "memory_free_mb": mem.free // (1024 * 1024),
            "memory_total_mb": mem.total // (1024 * 1024),
            "temperature_c": temp,
            "power_draw_w": round(power_mw / 1000.0, 1),
        }
    except Exception as exc:
        return {
            "device_name": "unavailable",
            "gpu_utilization_pct": 0,
            "memory_utilization_pct": 0,
            "memory_used_mb": 0,
            "memory_free_mb": 0,
            "memory_total_mb": 0,
            "temperature_c": 0,
            "power_draw_w": 0.0,
            "error": str(exc),
        }
