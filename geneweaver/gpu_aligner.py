"""CUDA alignment kernel via Numba."""
import numpy as np
from numba import cuda

from .memory import gpu_memory, safe_chunk_size
from .parser import PAM_LEN

G_CODE = 2
THREADS_PER_BLOCK = 256


@cuda.jit
def align_kernel(genome, guide, g_len, max_mm, out):
    """One thread = one genome window. out[i] = mismatches, or -1 if no hit."""
    i = cuda.grid(1)
    if i >= out.size:           # bounds check: grid is rounded up
        return
    if genome[i + g_len + 1] != G_CODE or genome[i + g_len + 2] != G_CODE:
        out[i] = -1
        return
    mm = 0
    for j in range(g_len):
        if genome[i + j] != guide[j]:
            mm += 1
            if mm > max_mm:
                break
    out[i] = mm if mm <= max_mm else -1


class GpuAligner:
    """Owns pre-allocated device buffers so chunks reuse GPU memory."""

    def __init__(self, guide: np.ndarray, max_mismatches: int, max_chunk_size: int):
        self.g_len = len(guide)
        self.pat_len = self.g_len + PAM_LEN
        self.max_mm = max_mismatches
        self.max_chunk = max_chunk_size
        self.d_guide = cuda.to_device(guide)
        self.d_genome = cuda.device_array(max_chunk_size, dtype=np.uint8)
        self.d_out = cuda.device_array(max_chunk_size, dtype=np.int8)
        self._warmup()

    def _warmup(self):
        """Trigger JIT compilation so it isn't counted in benchmarks."""
        self.align(np.zeros(self.pat_len + 1, dtype=np.uint8))

    def align(self, chunk: np.ndarray):
        n = len(chunk)
        if n > self.max_chunk:
            raise ValueError("chunk larger than allocated GPU buffer")
        n_windows = n - self.pat_len + 1
        if n_windows <= 0:
            return []
        self.d_genome[:n].copy_to_device(chunk)          # Host -> Device
        blocks = (n_windows + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK
        align_kernel[blocks, THREADS_PER_BLOCK](
            self.d_genome[:n], self.d_guide, self.g_len, self.max_mm, self.d_out[:n_windows]
        )
        res = self.d_out[:n_windows].copy_to_host()      # Device -> Host
        idx = np.flatnonzero(res >= 0)
        return list(zip(idx.tolist(), res[idx].tolist()))


def build_aligner(guide, max_mismatches, chunk_size, min_chunk=1 << 16):
    """Create a GpuAligner that cannot die with CUDA_OUT_OF_MEMORY on start-up.

    1. Clamp the requested chunk size to what fits in free VRAM.
    2. If the allocation still fails, halve the chunk size and retry.
    Returns (aligner, chunk_size_actually_used).
    """
    free, _ = gpu_memory()
    size = safe_chunk_size(free, chunk_size)
    while True:
        try:
            return GpuAligner(guide, max_mismatches, size), size
        except Exception as exc:                      # numba raises CudaAPIError
            if "OUT_OF_MEMORY" not in str(exc).upper() or size // 2 < min_chunk:
                raise
            size //= 2