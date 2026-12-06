"""Quick CPU vs GPU benchmark on one file. Use audit.py for the formal review run."""
import argparse
import json
import os

import psutil

from geneweaver.pipeline import scan


def run(backend, a):
    hits, stats = scan(a.fasta, a.guide, a.max_mismatches, a.chunk_size, backend)
    stats["backend"] = backend
    stats["hits"] = len(hits)
    stats["ram_mb"] = psutil.Process().memory_info().rss / 1e6
    print(f"[{backend.upper()}] total {stats['seconds']:.2f}s | align {stats['align_seconds']:.2f}s "
          f"| {stats['align_bp_per_sec']/1e6:.2f} Mbp/s | {len(hits)} hits | RAM {stats['ram_mb']:.0f} MB")
    return hits, stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("fasta")
    p.add_argument("--guide", default="GACGCATAAAGATGAGACGC")
    p.add_argument("--max-mismatches", type=int, default=4)
    p.add_argument("--chunk-size", type=int, default=4_000_000)
    p.add_argument("--mode", choices=["cpu", "gpu", "both"], default="both")
    p.add_argument("--out", default="results/benchmark.json")
    a = p.parse_args()

    results, hitsets = {}, {}
    for backend in (["cpu", "gpu"] if a.mode == "both" else [a.mode]):
        hits, stats = run(backend, a)
        results[backend] = stats
        hitsets[backend] = {(h.chrom, h.pos, h.mismatches) for h in hits}

    if a.mode == "both":
        match = hitsets["cpu"] == hitsets["gpu"]
        speedup = results["cpu"]["align_seconds"] / results["gpu"]["align_seconds"]
        results["align_speedup"] = speedup
        results["outputs_match"] = match
        print(f"Alignment speedup: {speedup:.1f}x | GPU matches CPU: {match}")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()