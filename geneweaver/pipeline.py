"""Shared scan loop used by the benchmark, audit and TUI."""
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

from .cpu_aligner import align_chunk_cpu
from .parser import PAM_LEN, encode_sequence, iter_chunks


@dataclass
class Hit:
    chrom: str
    pos: int
    mismatches: int


def scan(
    fasta: str,
    guide: str,
    max_mismatches: int = 4,
    chunk_size: int = 1_000_000,
    backend: str = "cpu",
    on_progress: Optional[Callable[[int, int, int], None]] = None,
):
    """Scan a FASTA file. Returns (hits, stats).

    on_progress(chunks_done, bp_done, hits_so_far) is called after each chunk.
    stats["align_seconds"] covers only the alignment work (for the GPU this
    includes host<->device transfers), excluding FASTA parsing and encoding.
    """
    guide_enc = encode_sequence(guide.upper())
    overlap = len(guide_enc) + PAM_LEN - 1

    aligner = None
    if backend == "gpu":
        from .gpu_aligner import build_aligner   # lazy: CPU mode needs no CUDA
        aligner, chunk_size = build_aligner(guide_enc, max_mismatches, chunk_size)

    hits: List[Hit] = []
    chunks = bp = 0
    align_t = 0.0
    t0 = time.perf_counter()
    for chunk in iter_chunks(fasta, chunk_size, overlap):
        a0 = time.perf_counter()
        if aligner:
            local = aligner.align(chunk.data)
        else:
            local = align_chunk_cpu(chunk.data, guide_enc, max_mismatches)
        align_t += time.perf_counter() - a0
        hits.extend(Hit(chunk.chrom, chunk.offset + p, m) for p, m in local)
        chunks += 1
        bp += chunk.new_bp
        if on_progress:
            on_progress(chunks, bp, len(hits))

    elapsed = time.perf_counter() - t0
    stats = {
        "seconds": elapsed,
        "align_seconds": align_t,
        "bp": bp,
        "chunks": chunks,
        "chunk_size": chunk_size,
        "bp_per_sec": bp / elapsed if elapsed else 0.0,
        "align_bp_per_sec": bp / align_t if align_t else 0.0,
    }
    return hits, stats