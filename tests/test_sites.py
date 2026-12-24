import os
import tempfile

import numpy as np

from geneweaver.parser import revcomp_str
from geneweaver.pipeline import scan, top_sites

GUIDE = "GACGCATAAAGATGAGACGC"


def write_fasta():
    rng = np.random.default_rng(3)
    s = list("".join(rng.choice(list("ACGT"), 3000)))
    fwd = GUIDE[:5] + "T" + GUIDE[6:] + "AGG"                 # 1 mismatch, forward strand
    rev = revcomp_str(GUIDE + "TGG")                           # perfect match, reverse strand
    s[200:200 + len(fwd)] = fwd
    s[1500:1500 + len(rev)] = rev
    path = os.path.join(tempfile.mkdtemp(), "t.fa")
    with open(path, "w") as f:
        f.write(">c1\n" + "".join(s) + "\n")
    return path


def test_top_sites_scores_and_strands():
    path = write_fasta()
    hits, _ = scan(path, GUIDE, 2, 1000, "cpu", strands="both")
    rows = top_sites(path, hits, GUIDE)
    by = {(r["pos"], r["strand"]): r for r in rows}
    assert by[(1500, "-")]["mm"] == 0 and by[(1500, "-")]["severity"] == "High"
    assert by[(1500, "-")]["seq"] == GUIDE + "TGG"            # shown in guide orientation
    assert by[(200, "+")]["mm"] == 1
    assert rows == sorted(rows, key=lambda r: (-r["score"], r["mm"], r["chrom"], r["pos"]))