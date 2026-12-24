import numpy as np
import pytest

from geneweaver.cpu_aligner import align_chunk_cpu
from geneweaver.parser import encode_sequence

GUIDE = "GACGCATAAAGATGAGACGC"


def genome(n=2500, seed=5):
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 4, n).astype(np.uint8)
    site = encode_sequence(GUIDE + "AGG")
    for pos in (0, 255, 256, 700, n - 23):      # block edges and both ends of the chunk
        g[pos: pos + 23] = site
    g[300] = 4                                   # an N base must count as a mismatch
    return g


@pytest.mark.parametrize("kernel", ["global", "shared"])
def test_kernel_matches_cpu(kernel):
    cuda = pytest.importorskip("numba.cuda")
    if not cuda.is_available():
        pytest.skip("no CUDA device")
    from geneweaver.gpu_aligner import GpuAligner
    g, guide = genome(), encode_sequence(GUIDE)
    assert set(GpuAligner(guide, 4, len(g), kernel).align(g)) == set(align_chunk_cpu(g, guide, 4))


def test_short_chunk_returns_nothing():
    cuda = pytest.importorskip("numba.cuda")
    if not cuda.is_available():
        pytest.skip("no CUDA device")
    from geneweaver.gpu_aligner import GpuAligner
    guide = encode_sequence(GUIDE)
    assert GpuAligner(guide, 4, 100, "shared").align(np.zeros(10, dtype=np.uint8)) == []