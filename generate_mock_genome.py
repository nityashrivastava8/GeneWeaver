"""Create a mock genome FASTA with planted CRISPR off-target sites."""
import argparse

import numpy as np

BASES = np.frombuffer(b"ACGT", dtype=np.uint8)


def make_chromosome(rng, n, guide, plants):
    seq = BASES[rng.integers(0, 4, n)]
    for _ in range(plants):
        pos = int(rng.integers(0, n - len(guide) - 3))
        site = list(guide)
        for idx in rng.choice(len(guide), int(rng.integers(0, 4)), replace=False):
            site[idx] = str(rng.choice([b for b in "ACGT" if b != site[idx]]))
        seq[pos: pos + len(guide) + 3] = np.frombuffer(("".join(site) + "AGG").encode(), dtype=np.uint8)
    return seq.tobytes().decode()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/mock_genome.fa")
    p.add_argument("--size-mbp", type=float, default=10)
    p.add_argument("--chromosomes", type=int, default=2)
    p.add_argument("--guide", default="GACGCATAAAGATGAGACGC")
    p.add_argument("--plants", type=int, default=200, help="planted sites per chromosome")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    rng = np.random.default_rng(a.seed)
    n = int(a.size_mbp * 1_000_000 / a.chromosomes)
    with open(a.out, "w") as f:
        for c in range(1, a.chromosomes + 1):
            s = make_chromosome(rng, n, a.guide.upper(), a.plants)
            f.write(f">chr{c}\n")
            for i in range(0, len(s), 80):
                f.write(s[i: i + 80] + "\n")
    print(f"Wrote {a.out} ({a.size_mbp} Mbp, {a.chromosomes} chromosomes)")


if __name__ == "__main__":
    main()