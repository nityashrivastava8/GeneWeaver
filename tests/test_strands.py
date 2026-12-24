import numpy as np

from geneweaver.parser import encode_sequence, revcomp_codes, revcomp_str
from geneweaver.pipeline import align_chunk

GUIDE = "GACGCATAAAGATGAGACGC"
G = encode_sequence(GUIDE)
PAT = len(GUIDE) + 3


def genome_with_reverse_site(at=100, n=400):
    rng = np.random.default_rng(1)
    g = rng.integers(0, 4, n).astype(np.uint8)
    g[at: at + PAT] = encode_sequence(revcomp_str(GUIDE + "AGG"))   # the site as seen on the other strand
    return g


def test_revcomp_roundtrip():
    assert revcomp_str(revcomp_str(GUIDE)) == GUIDE
    a = encode_sequence(GUIDE)
    assert (revcomp_codes(revcomp_codes(a)) == a).all()


def test_reverse_site_found_only_on_minus_strand():
    g = genome_with_reverse_site()
    assert (100, 0, "-") in align_chunk(g, G, 2, None, "-")
    assert not [h for h in align_chunk(g, G, 0, None, "+") if h[0] == 100]
    both = align_chunk(g, G, 0, None, "both")
    assert (100, 0, "-") in both


def test_forward_hits_unchanged_by_both_mode():
    g = genome_with_reverse_site()
    g[10: 10 + PAT] = encode_sequence(GUIDE + "AGG")
    plus = set(align_chunk(g, G, 2, None, "+"))
    assert plus <= set(align_chunk(g, G, 2, None, "both"))