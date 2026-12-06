"""Pure-Python CPU baseline (Week 1). Intentionally unoptimised."""
from typing import List, Tuple

import numpy as np

G_CODE = 2


def align_chunk_cpu(seq: np.ndarray, guide: np.ndarray, max_mismatches: int) -> List[Tuple[int, int]]:
    """Slide a guide+PAM(NGG) window over `seq`.

    Returns (position, mismatches) for every window whose guide region has
    <= max_mismatches and whose PAM is NGG.
    """
    s = seq.tolist()      # plain ints: fair pure-Python baseline
    g = guide.tolist()
    g_len = len(g)
    pat_len = g_len + 3
    hits = []
    for i in range(len(s) - pat_len + 1):
        if s[i + g_len + 1] != G_CODE or s[i + g_len + 2] != G_CODE:
            continue
        mm = 0
        for j in range(g_len):
            if s[i + j] != g[j]:
                mm += 1
                if mm > max_mismatches:
                    break
        else:
            hits.append((i, mm))
    return hits