"""Week 4 benchmark: global-memory kernel vs shared-memory kernel on the same genome (needs a GPU).

    python kernel_bench.py data/big_genome.fa
"""
import argparse
import json
import os

from geneweaver.pipeline import scan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fasta")
    ap.add_argument("--guide", default="GACGCATAAAGATGAGACGC")
    ap.add_argument("--max-mismatches", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=4_000_000)
    ap.add_argument("--repeats", type=int, default=3, help="the fastest run is reported")
    ap.add_argument("--out-dir", default="results")
    a = ap.parse_args()

    res, hitsets = {}, {}
    for kernel in ("global", "shared"):
        runs = [scan(a.fasta, a.guide, a.max_mismatches, a.chunk_size, "gpu", kernel=kernel) for _ in range(a.repeats)]
        best = min((s for _, s in runs), key=lambda s: s["align_seconds"])
        hitsets[kernel] = {(h.chrom, h.pos, h.mismatches) for h in runs[0][0]}
        res[kernel] = {"align_seconds": best["align_seconds"], "mbp_per_sec": best["align_bp_per_sec"] / 1e6,
                       "hits": len(runs[0][0]), "bp": best["bp"]}
        print(f"[{kernel:>6}] align {best['align_seconds']:.3f}s | {res[kernel]['mbp_per_sec']:.1f} Mbp/s | {len(runs[0][0])} hits")

    match = hitsets["global"] == hitsets["shared"]
    gain = res["global"]["align_seconds"] / res["shared"]["align_seconds"]
    out = {**res, "shared_vs_global_speedup": gain, "outputs_match": match}
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "kernel_bench.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(a.out_dir, "kernel_bench.md"), "w") as f:
        f.write(f"""# Kernel benchmark: global vs shared memory

| Kernel | Alignment time (s) | Throughput (Mbp/s) | Hits |
|---|---|---|---|
| Global memory | {res['global']['align_seconds']:.3f} | {res['global']['mbp_per_sec']:.1f} | {res['global']['hits']} |
| Shared memory | {res['shared']['align_seconds']:.3f} | {res['shared']['mbp_per_sec']:.1f} | {res['shared']['hits']} |

- Shared vs global: **{gain:.2f}x**
- Outputs identical: **{match}**
""")
    print(f"Shared vs global: {gain:.2f}x | outputs identical: {match}")


if __name__ == "__main__":
    main()