"""Shared scan loop used by the benchmark, audit, web interface and dashboard."""
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

from .cpu_aligner import align_chunk_cpu
from .parser import PAM_LEN, encode_sequence, iter_chunks, revcomp_codes, revcomp_str, stream_fasta
from .scoring import score_site


@dataclass
class Hit:
    chrom: str
    pos: int              # leftmost coordinate of the site on the forward strand
    mismatches: int
    strand: str = "+"


def align_chunk(data, guide_enc, max_mismatches, aligner=None, strands="+"):
    """Align one chunk on the CPU (aligner=None) or GPU. strands: '+', '-' or 'both'.

    The reverse strand is searched by reverse-complementing the chunk and reusing the
    same kernel, then mapping positions back. Returns [(pos, mismatches, strand), ...].
    """
    pat = len(guide_enc) + PAM_LEN

    def run(d):
        return aligner.align(d) if aligner else align_chunk_cpu(d, guide_enc, max_mismatches)

    out = []
    if strands in ("+", "both"):
        out += [(p, m, "+") for p, m in run(data)]
    if strands in ("-", "both"):
        n = len(data)
        out += [(n - p - pat, m, "-") for p, m in run(revcomp_codes(data))]
    return out


def scan(
    fasta: str,
    guide: str,
    max_mismatches: int = 4,
    chunk_size: int = 1_000_000,
    backend: str = "cpu",
    on_progress: Optional[Callable[[int, int, int], None]] = None,
    strands: str = "+",
    kernel: str = "shared",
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
        aligner, chunk_size = build_aligner(guide_enc, max_mismatches, chunk_size, kernel)

    hits: List[Hit] = []
    chunks = bp = 0
    align_t = 0.0
    t0 = time.perf_counter()
    for chunk in iter_chunks(fasta, chunk_size, overlap):
        a0 = time.perf_counter()
        local = align_chunk(chunk.data, guide_enc, max_mismatches, aligner, strands)
        align_t += time.perf_counter() - a0
        hits.extend(Hit(chunk.chrom, chunk.offset + p, m, s) for p, m, s in local)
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
        "strands": strands,
        "kernel": kernel if backend == "gpu" else "cpu",
    }
    return hits, stats


def top_sites(fasta, hits, guide, limit=100, candidates=2000):
    """Most severe sites with their sequences, scores and severity.

    Candidates are pre-selected by fewest mismatches (a cheap proxy), then scored.
    """
    guide = guide.upper()
    pat = len(guide) + PAM_LEN
    need = {}
    for h in sorted(hits, key=lambda h: (h.mismatches, h.chrom, h.pos))[:candidates]:
        need.setdefault(h.chrom, []).append(h)
    rows = []
    for chrom, seq in stream_fasta(fasta):
        for h in need.get(chrom, []):
            site = seq[h.pos: h.pos + pat].upper()
            if h.strand == "-":
                site = revcomp_str(site)          # show every site in guide orientation
            score, sev = score_site(site, guide)
            rows.append({"chrom": chrom, "pos": h.pos, "strand": h.strand, "mm": h.mismatches,
                         "seq": site, "score": round(score, 4), "severity": sev})
    rows.sort(key=lambda r: (-r["score"], r["mm"], r["chrom"], r["pos"]))
    return rows[:limit]