"""Memory check (Mid-Project Review): stream a massive dataset on the GPU with no OOM.

Shows that VRAM use stays flat for the whole run (buffers are allocated once and
reused), so genome size does not matter, only chunk size does.

  python memory_check.py --synthetic-gbp 1 --stress      # 1 Gbp generated on the fly
  python memory_check.py --fasta data/big_genome.fa      # a real file
"""
import argparse
import gc
import json
import os
import time

import numpy as np
import psutil

from geneweaver.gpu_aligner import build_aligner
from geneweaver.memory import gpu_memory
from geneweaver.parser import PAM_LEN, chunk_array, encode_sequence, iter_chunks

BLOCK = 64_000_000   # bases generated at a time in synthetic mode


def synthetic_chunks(total_bp, chunk_size, overlap, seed=0):
    """Random genome generated block by block; nothing is written to disk."""
    rng = np.random.default_rng(seed)
    done = block_id = 0
    while done < total_bp:
        n = min(BLOCK, total_bp - done)
        enc = rng.integers(0, 4, n, dtype=np.uint8)
        yield from chunk_array(f"synthetic{block_id}", enc, chunk_size, overlap)
        done += n
        block_id += 1


def mb(x):
    return round(x / 1e6, 1)


def main():
    ap = argparse.ArgumentParser(description="GeneWeaver GPU memory check")
    ap.add_argument("--fasta", help="real FASTA file (otherwise synthetic data is used)")
    ap.add_argument("--synthetic-gbp", type=float, default=1.0, help="synthetic genome size in Gbp")
    ap.add_argument("--guide", default="GACGCATAAAGATGAGACGC")
    ap.add_argument("--max-mismatches", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=8_000_000)
    ap.add_argument("--sample-every", type=int, default=10, help="sample VRAM every N chunks")
    ap.add_argument("--kernel", choices=["shared", "global"], default="shared")
    ap.add_argument("--stress", action="store_true", help="also request an absurdly large chunk size")
    ap.add_argument("--out", default="results/memory_check.json")
    a = ap.parse_args()

    guide = encode_sequence(a.guide.upper())
    overlap = len(guide) + PAM_LEN - 1
    free0, total = gpu_memory()
    print(f"GPU VRAM: {mb(total)} MB total, {mb(free0)} MB free")

    report = {"vram_total_mb": mb(total), "vram_free_start_mb": mb(free0)}

    if a.stress:
        stress_aligner, granted = build_aligner(guide, a.max_mismatches, total, a.kernel)
        report["stress_requested_chunk"] = total
        report["stress_granted_chunk"] = granted
        print(f"Stress: requested {total:,} bases per chunk, auto-reduced to {granted:,} (no OOM)")
        del stress_aligner
        gc.collect()
        free0, _ = gpu_memory()

    status, error = "PASS", None
    free_ready = min_free = free0
    bp = chunks = hits = 0
    size = a.chunk_size
    t0 = time.perf_counter()
    proc = psutil.Process()
    peak_rss = proc.memory_info().rss
    try:
        aligner, size = build_aligner(guide, a.max_mismatches, a.chunk_size, a.kernel)
        free_ready, _ = gpu_memory()
        min_free = free_ready
        if a.fasta:
            source = iter_chunks(a.fasta, size, overlap)
        else:
            source = synthetic_chunks(int(a.synthetic_gbp * 1e9), size, overlap)
        for chunk in source:
            hits += len(aligner.align(chunk.data))
            bp += chunk.new_bp
            chunks += 1
            if chunks % a.sample_every == 0:
                free, _ = gpu_memory()
                min_free = min(min_free, free)
                peak_rss = max(peak_rss, proc.memory_info().rss)
                print(f"\r{bp/1e6:,.0f} Mbp | free VRAM {mb(free)} MB", end="", flush=True)
        print()
    except Exception as exc:   # includes CUDA_ERROR_OUT_OF_MEMORY
        status, error = "FAIL", f"{type(exc).__name__}: {exc}"

    elapsed = time.perf_counter() - t0
    growth = mb(free_ready - min_free)
    report.update({
        "status": status,
        "error": error,
        "chunk_size_used": size,
        "vram_used_by_pipeline_mb": mb(free0 - free_ready),
        "vram_min_free_mb": mb(min_free),
        "vram_growth_during_run_mb": growth,
        "vram_flat": growth < 64,
        "bp_processed": bp,
        "chunks": chunks,
        "hits": hits,
        "seconds": round(elapsed, 2),
        "throughput_mbp_s": round(bp / elapsed / 1e6, 1) if elapsed else 0,
        "host_peak_rss_mb": mb(peak_rss),
    })
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()