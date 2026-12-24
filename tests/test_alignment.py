import numpy as np
import pytest

from geneweaver.cpu_aligner import align_chunk_cpu
from geneweaver.parser import chunk_array, encode_sequence

GUIDE = "GACGCATAAAGATGAGACGC"
PAT_LEN = len(GUIDE) + 3


def make_genome(n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 4, n).astype(np.uint8)
    site = encode_sequence(GUIDE + "AGG")
    for pos in (5, 9_990, 19_900):          # includes spots near chunk edges
        g[pos: pos + PAT_LEN] = site
    return g


def test_exact_site_found():
    g = make_genome()
    hits = dict(align_chunk_cpu(g, encode_sequence(GUIDE), 0))
    assert hits[5] == 0


def test_chunking_does_not_miss_boundary_sites():
    g = make_genome()
    guide = encode_sequence(GUIDE)
    whole = set(align_chunk_cpu(g, guide, 3))
    chunked = set()
    for c in chunk_array("chr1", g, 10_000, PAT_LEN - 1):
        chunked |= {(c.offset + p, m) for p, m in align_chunk_cpu(c.data, guide, 3)}
    assert whole == chunked


def test_gpu_matches_cpu():
    cuda = pytest.importorskip("numba.cuda")
    if not cuda.is_available():
        pytest.skip("no CUDA device")
    from geneweaver.gpu_aligner import GpuAligner
    g = make_genome()
    guide = encode_sequence(GUIDE)
    expected = set(align_chunk_cpu(g, guide, 3))
    for kernel in ("global", "shared"):          # both kernels must agree with the CPU
        assert set(GpuAligner(guide, 3, len(g), kernel).align(g)) == expected, kernel