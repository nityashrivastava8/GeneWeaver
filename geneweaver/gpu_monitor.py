"""Live GPU statistics for the dashboards (NVML via nvidia-ml-py, Numba as a fallback)."""


def _text(v):
    return v.decode() if isinstance(v, bytes) else str(v)


class GpuMonitor:
    def __init__(self):
        self.nvml, self.count = None, 0
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nvml, self.count = pynvml, pynvml.nvmlDeviceGetCount()
        except Exception:
            pass

    def snapshot(self):
        """One dict per GPU: index, name, mem_used_mb, mem_total_mb, util_pct, temp_c."""
        out = []
        if self.nvml:
            n = self.nvml
            for i in range(self.count):
                try:
                    h = n.nvmlDeviceGetHandleByIndex(i)
                    mem, util = n.nvmlDeviceGetMemoryInfo(h), n.nvmlDeviceGetUtilizationRates(h)
                    try:
                        temp = n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU)
                    except Exception:
                        temp = None
                    out.append({"index": i, "name": _text(n.nvmlDeviceGetName(h)),
                                "mem_used_mb": mem.used / 1e6, "mem_total_mb": mem.total / 1e6,
                                "util_pct": util.gpu, "temp_c": temp})
                except Exception:
                    continue
            return out
        try:                                   # fallback: memory only
            from numba import cuda
            if cuda.is_available():
                free, total = cuda.current_context().get_memory_info()
                out.append({"index": 0, "name": _text(cuda.get_current_device().name),
                            "mem_used_mb": (total - free) / 1e6, "mem_total_mb": total / 1e6,
                            "util_pct": None, "temp_c": None})
        except Exception:
            pass
        return out


def gpu_count() -> int:
    """Number of CUDA GPUs (without creating a CUDA context when NVML is available)."""
    m = GpuMonitor()
    if m.count:
        return m.count
    try:
        from numba import cuda
        return len(cuda.gpus) if cuda.is_available() else 0
    except Exception:
        return 0


def format_gpu(snaps, width=24):
    """Plain-text lines for a dashboard panel."""
    if not snaps:
        return "No NVIDIA GPU detected (CPU mode)"
    lines = []
    for s in snaps:
        frac = s["mem_used_mb"] / s["mem_total_mb"] if s["mem_total_mb"] else 0
        bar = "\u2588" * int(frac * width) + "\u2591" * (width - int(frac * width))
        util = "n/a" if s["util_pct"] is None else f"{s['util_pct']}%"
        temp = "" if s["temp_c"] is None else f"  {s['temp_c']} C"
        lines.append(f"GPU {s['index']} {s['name']}\n  memory {bar} {s['mem_used_mb']:,.0f} / {s['mem_total_mb']:,.0f} MB"
                     f"\n  core utilization {util}{temp}")
    return "\n".join(lines)