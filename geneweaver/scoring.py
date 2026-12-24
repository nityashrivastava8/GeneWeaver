"""Off-target severity scoring (Week 3).

Uses position weights from the MIT specificity model (Hsu et al., 2013), as I recall them:
verify the table against the paper before citing it. A mismatch next to the PAM
(the seed region) strongly blocks Cas9 cutting, while mismatches far from the PAM are
tolerated, so sites with distant mismatches are the MOST severe.

score = probability-like cutting likelihood in [0, 1]; 1.0 = perfect match.
"""

# Weight of a mismatch at each guide position, 5' end (PAM-distal) to 3' end (PAM-proximal).
MIT_WEIGHTS = [0, 0, 0.014, 0, 0, 0.395, 0.317, 0, 0.389, 0.079,
               0.445, 0.508, 0.613, 0.851, 0.732, 0.828, 0.615, 0.804, 0.685, 0.583]

HIGH, MEDIUM = 0.2, 0.05     # severity thresholds (tunable)


def _weights(length):
    w = MIT_WEIGHTS
    return w[-length:] if length <= len(w) else [w[0]] * (length - len(w)) + w


def mismatch_positions(site: str, guide: str):
    """Indexes (0 = PAM-distal end) where the site differs from the guide."""
    return [i for i, (a, b) in enumerate(zip(site[:len(guide)], guide)) if a != b]


def off_target_score(positions, guide_len: int = 20) -> float:
    n = len(positions)
    if n == 0:
        return 1.0
    w = _weights(guide_len)
    score = 1.0
    for p in positions:
        score *= 1.0 - w[p]
    if n > 1:
        d = (max(positions) - min(positions)) / (n - 1)
        score *= 1.0 / (((guide_len - 1 - d) / (guide_len - 1)) * 4.0 + 1.0)
    return score / (n * n)


def severity(score: float) -> str:
    return "High" if score >= HIGH else "Medium" if score >= MEDIUM else "Low"


def score_site(site: str, guide: str):
    """Return (score, severity) for a guide+PAM site in guide orientation."""
    s = off_target_score(mismatch_positions(site, guide), len(guide))
    return s, severity(s)