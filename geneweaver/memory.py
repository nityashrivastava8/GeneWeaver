"""GPU memory helpers for the Mid-Project memory check."""

BYTES_PER_BASE = 2                    # one uint8 genome byte + one int8 result byte per base
DEFAULT_RESERVE = 256 * 1024 ** 2     # VRAM left free for the driver / other processes


def safe_chunk_size(free_bytes, requested, fraction=0.5, reserve=DEFAULT_RESERVE, minimum=1 << 16):
    """Largest chunk (in bases) that fits in `fraction` of the free VRAM.

    Never returns more than `requested`, never less than `minimum`.
    """
    usable = max(0, int((free_bytes - reserve) * fraction))
    return max(minimum, min(requested, usable // BYTES_PER_BASE))


def gpu_memory():
    """Return (free_bytes, total_bytes) for the current CUDA device."""
    from numba import cuda
    free, total = cuda.current_context().get_memory_info()
    return free, total