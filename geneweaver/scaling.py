"""Multi-GPU scaling with Dask (Week 3).

One Dask worker process per GPU; each worker owns its own GPU aligner. The client streams
chunks to the workers and Dask balances them, so a faster worker automatically takes more.

    python -m geneweaver.scaling data/big_genome.fa --workers 2 --verify
"""
import argparse
import json
import os
import time
from collections import deque

from .dist_worker import align_task, init_worker
from .parser import PAM_LEN, iter_chunks
from .pipeline import Hit, scan


def scan_distributed(fasta, guide, max_mismatches=4, chunk_size=4_000_000, backend="gpu", workers=None,
                     strands="+", kernel="shared", on_progress=None):
    """Same contract as pipeline.scan, plus stats['per_worker']. Returns (hits, stats)."""
    from dask.distributed import Client, LocalCluster
    from .gpu_monitor import gpu_count

    n_gpus = gpu_count() if backend == "gpu" else 0
    if backend == "gpu" and n_gpus == 0:
        raise RuntimeError("No CUDA GPU found. Use backend='cpu' or run on a GPU machine.")
    workers = workers or (n_gpus if backend == "gpu" else (os.cpu_count() or 2))

    cluster = LocalCluster(n_workers=workers, threads_per_worker=1, processes=True, dashboard_address=None)  # type: ignore[arg-type]
    client = Client(cluster)
    try:
        client.wait_for_workers(workers)
        # Initialise through tasks (not client.run) so setup runs on the same thread that later runs the
        # chunks: CUDA contexts are per thread.
        futures = [client.submit(init_worker, guide, max_mismatches, chunk_size, backend, kernel, n_gpus,
                                 workers=[addr], pure=False) for addr in list(client.scheduler_info()["workers"])]
        infos = [f.result() for f in futures]
        chunk_size = min(i["chunk"] for i in infos)            # smallest buffer any worker could allocate
        overlap = len(guide) + PAM_LEN - 1
        per = {}
        hits, pending = [], deque()
        state = {"chunks": 0, "bp": 0}

        def collect():
            r = pending.popleft().result()
            hits.extend(Hit(r["chrom"], r["offset"] + p, m, s) for p, m, s in r["hits"])
            w = per.setdefault(r["worker"], {"gpu": r["gpu"], "device": r["device"],
                                             "chunks": 0, "bp": 0, "seconds": 0.0})
            w["chunks"] += 1; w["bp"] += r["bp"]; w["seconds"] += r["seconds"]
            state["chunks"] += 1; state["bp"] += r["bp"]
            if on_progress:
                on_progress(state["chunks"], state["bp"], len(hits))

        t0 = time.perf_counter()
        for chunk in iter_chunks(fasta, chunk_size, overlap):
            pending.append(client.submit(align_task, chunk.data, chunk.chrom, chunk.offset,
                                         chunk.new_bp, strands, pure=False))
            if len(pending) >= max(2, 2 * workers):          # bounded in-flight work keeps memory flat
                collect()
        while pending:
            collect()
        elapsed = time.perf_counter() - t0
    finally:
        client.close()
        cluster.close()

    stats = {"seconds": elapsed, "align_seconds": sum(w["seconds"] for w in per.values()),
             "bp": state["bp"], "chunks": state["chunks"], "chunk_size": chunk_size,
             "bp_per_sec": state["bp"] / elapsed if elapsed else 0.0, "strands": strands,
             "kernel": kernel if backend == "gpu" else "cpu", "workers": workers,
             "per_worker": {str(k): v for k, v in sorted(per.items())}}
    return hits, stats


def print_balance(stats):
    print(f"{'Worker':<8}{'GPU':<22}{'Chunks':>8}{'Mbp':>10}{'Compute (s)':>14}")
    for k, w in stats["per_worker"].items():
        print(f"{k:<8}{str(w['gpu'])[:20]:<22}{w['chunks']:>8}{w['bp']/1e6:>10.1f}{w['seconds']:>14.2f}")


def main():
    ap = argparse.ArgumentParser(description="GeneWeaver multi-GPU scan with Dask")
    ap.add_argument("fasta")
    ap.add_argument("--guide", default="GACGCATAAAGATGAGACGC")
    ap.add_argument("--max-mismatches", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=4_000_000)
    ap.add_argument("--backend", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--kernel", choices=["shared", "global"], default="shared")
    ap.add_argument("--strands", choices=["+", "-", "both"], default="+")
    ap.add_argument("--workers", type=int, default=None, help="default: one per GPU")
    ap.add_argument("--verify", action="store_true", help="also run single-process and compare results")
    ap.add_argument("--out", default="results/scaling.json")
    a = ap.parse_args()

    hits, stats = scan_distributed(a.fasta, a.guide, a.max_mismatches, a.chunk_size, a.backend,
                                   a.workers, a.strands, a.kernel)
    print(f"Dask: {len(hits)} sites in {stats['seconds']:.2f}s with {stats['workers']} worker(s)")
    print_balance(stats)
    result = {"dask": {k: v for k, v in stats.items()}, "hits": len(hits)}

    if a.verify:
        single, s1 = scan(a.fasta, a.guide, a.max_mismatches, a.chunk_size, a.backend,
                          strands=a.strands, kernel=a.kernel)
        key = lambda hs: {(h.chrom, h.pos, h.mismatches, h.strand) for h in hs}
        same = key(single) == key(hits)
        result.update(single_seconds=s1["seconds"], speedup_vs_single=s1["seconds"] / stats["seconds"],
                      outputs_match=same)
        print(f"Single process: {s1['seconds']:.2f}s | speedup {result['speedup_vs_single']:.2f}x | "
              f"identical results: {same}")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()