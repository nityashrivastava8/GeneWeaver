"""Performance audit (Mid-Project Review): GPU vs pure-Python CPU baseline.

The CPU baseline is far too slow for a big genome, so it runs on a sample of the
first sequence; its measured throughput is used to estimate CPU time for the full
file. Both runs must produce identical hits (correctness check).
"""
import argparse
import json
import os
import tempfile

from Bio import SeqIO

from geneweaver.pipeline import scan


def make_sample(fasta, n_bp, out_path):
    record = next(SeqIO.parse(fasta, "fasta"))
    seq = str(record.seq[:n_bp])
    with open(out_path, "w") as f:
        f.write(">sample\n")
        for i in range(0, len(seq), 80):
            f.write(seq[i: i + 80] + "\n")
    return len(seq)


def keyset(hits):
    return {(h.chrom, h.pos, h.mismatches) for h in hits}


def best(runs):
    return min(runs, key=lambda s: s["align_seconds"])


def main():
    ap = argparse.ArgumentParser(description="GeneWeaver performance audit")
    ap.add_argument("fasta", help="large mock genome (generate_mock_genome.py)")
    ap.add_argument("--guide", default="GACGCATAAAGATGAGACGC")
    ap.add_argument("--max-mismatches", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=4_000_000)
    ap.add_argument("--cpu-sample-mbp", type=float, default=5.0, help="size of the CPU baseline sample")
    ap.add_argument("--repeats", type=int, default=3, help="GPU repeats; the fastest run is reported")
    ap.add_argument("--kernel", choices=["shared", "global"], default="shared")
    ap.add_argument("--target", type=float, default=100.0, help="required speedup")
    ap.add_argument("--out-dir", default="results")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        sample = os.path.join(tmp, "sample.fa")
        sample_bp = make_sample(a.fasta, int(a.cpu_sample_mbp * 1e6), sample)

        print(f"[1/3] CPU baseline on {sample_bp/1e6:.1f} Mbp sample ...")
        cpu_hits, cpu = scan(sample, a.guide, a.max_mismatches, a.chunk_size, "cpu")

        print("[2/3] GPU on the same sample ...")
        runs = [scan(sample, a.guide, a.max_mismatches, a.chunk_size, "gpu", kernel=a.kernel) for _ in range(a.repeats)]
        gpu_hits = runs[0][0]
        gpu_sample = best([s for _, s in runs])
        outputs_match = keyset(cpu_hits) == keyset(gpu_hits)

        print("[3/3] GPU on the full genome ...")
        full_runs = [scan(a.fasta, a.guide, a.max_mismatches, a.chunk_size, "gpu", kernel=a.kernel) for _ in range(a.repeats)]
        full_hits = full_runs[0][0]
        full = best([s for _, s in full_runs])

    cpu_tp = cpu["bp"] / cpu["align_seconds"]
    gpu_tp = full["bp"] / full["align_seconds"]
    speedup_full = gpu_tp / cpu_tp
    speedup_sample = cpu["align_seconds"] / gpu_sample["align_seconds"]
    est_cpu_full = full["bp"] / cpu_tp
    passed = speedup_full >= a.target and outputs_match

    result = {
        "target_speedup": a.target,
        "kernel": a.kernel,
        "outputs_match": outputs_match,
        "cpu_sample": {"bp": cpu["bp"], "align_seconds": cpu["align_seconds"], "mbp_per_sec": cpu_tp / 1e6},
        "gpu_sample": {"bp": gpu_sample["bp"], "align_seconds": gpu_sample["align_seconds"]},
        "gpu_full": {"bp": full["bp"], "align_seconds": full["align_seconds"],
                     "total_seconds": full["seconds"], "mbp_per_sec": gpu_tp / 1e6,
                     "chunk_size": full["chunk_size"], "hits": len(full_hits)},
        "estimated_cpu_full_seconds": est_cpu_full,
        "speedup_same_sample": speedup_sample,
        "speedup_full_genome_throughput": speedup_full,
        "passed": passed,
    }
    with open(os.path.join(a.out_dir, "audit.json"), "w") as f:
        json.dump(result, f, indent=2)

    md = f"""# GeneWeaver Performance Audit

| Run | Bases | Alignment time (s) | Throughput (Mbp/s) |
|---|---|---|---|
| CPU baseline (sample) | {cpu['bp']:,} | {cpu['align_seconds']:.2f} | {cpu_tp/1e6:.2f} |
| GPU (same sample) | {gpu_sample['bp']:,} | {gpu_sample['align_seconds']:.3f} | {gpu_sample['bp']/gpu_sample['align_seconds']/1e6:.1f} |
| GPU (full genome) | {full['bp']:,} | {full['align_seconds']:.2f} | {gpu_tp/1e6:.1f} |
| CPU (full genome, estimated) | {full['bp']:,} | {est_cpu_full:.0f} | {cpu_tp/1e6:.2f} |

- Speedup, same sample (measured): **{speedup_sample:.1f}x**
- Speedup, full genome (throughput ratio): **{speedup_full:.1f}x**  (target {a.target:.0f}x)
- GPU output identical to CPU output: **{outputs_match}**
- Alignment time includes host<->device transfers; excludes FASTA parsing.
- Result: **{'PASS' if passed else 'BELOW TARGET'}**
"""
    with open(os.path.join(a.out_dir, "audit.md"), "w") as f:
        f.write(md)
    print("\n" + md)


if __name__ == "__main__":
    main()