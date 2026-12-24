from geneweaver.scoring import mismatch_positions, off_target_score, score_site, severity

GUIDE = "GACGCATAAAGATGAGACGC"


def test_perfect_match_scores_one():
    assert off_target_score([]) == 1.0
    assert score_site(GUIDE + "AGG", GUIDE) == (1.0, "High")


def test_mismatch_near_pam_is_less_severe_than_far_from_pam():
    # index 0 is the PAM-distal end, index 19 touches the PAM; the seed region blocks cutting
    assert off_target_score([19]) < off_target_score([0])


def test_more_mismatches_score_lower():
    assert off_target_score([3, 8, 12, 17]) < off_target_score([3, 8]) < off_target_score([3])


def test_severity_bands():
    assert severity(0.5) == "High" and severity(0.1) == "Medium" and severity(0.01) == "Low"


def test_mismatch_positions():
    site = "TACGCATAAAGATGAGACGA" + "AGG"
    assert mismatch_positions(site, GUIDE) == [0, 19]