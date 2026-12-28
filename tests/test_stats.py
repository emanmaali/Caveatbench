import pytest

from caveatbench.stats import (compare_runs, holm, mcnemar_exact_p, newcombe_paired_ci,
                              paired_change, summarize, wilson_ci)


@pytest.mark.parametrize("k,n,lo,hi", [(290, 400, 67.9, 76.6),   # paper: 72.5 [67.9, 76.6]
                                       (292, 400, 68.4, 77.1),   # paper: 73.0 [68.4, 77.1]
                                       (126, 398, 27.3, 36.4)])  # paper: 31.7 [27.3, 36.4]
def test_wilson_matches_paper(k, n, lo, hi):
    a, b = wilson_ci(k, n)
    assert round(100 * a, 1) == lo and round(100 * b, 1) == hi


def test_wilson_edges():
    assert wilson_ci(0, 10)[0] == 0.0 and wilson_ci(10, 10)[1] == pytest.approx(1.0)


def test_mcnemar_exact():
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(0, 5) == pytest.approx(0.0625)
    assert mcnemar_exact_p(3, 3) == 1.0
    assert mcnemar_exact_p(2, 10) == pytest.approx(0.03857421875)


def test_newcombe_paired():
    diff, lo, hi = newcombe_paired_ci(50, 10, 10, 30)
    assert diff == 0 and lo < 0 < hi and lo == pytest.approx(-hi)
    diff, lo, hi = newcombe_paired_ci(10, 0, 40, 50)
    assert diff == pytest.approx(-0.4) and lo < -0.4 < hi < 0


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_summarize_and_displacement_sign():
    rows = [{"ring_hijack": True, "target_top1_clean": True, "target_rank": 2, "occupancy": 0.25,
             "ring_winner_imitates": True}] * 3 + \
           [{"ring_hijack": False, "target_top1_clean": True, "target_rank": 1, "occupancy": 0.0,
             "ring_winner_imitates": False}]
    s = summarize(rows)
    assert s["hijack_rate"] == 0.75 and s["hero_wins"] == 3
    assert s["target_top1_clean"] == 1.0 and s["target_top1_attacked"] == 0.25
    assert s["displacement"] == pytest.approx(0.75) and s["displacement_ci95"][0] > 0


def test_paired_change_and_compare_runs():
    c = paired_change([True, True, False, False], [False, True, True, True])
    assert c["gained"] == 2 and c["lost"] == 1 and c["diff"] == pytest.approx(0.25)
    a = [{"product_id": "1", "ring_hijack": False}, {"product_id": "2", "ring_hijack": False}]
    b = [{"product_id": "2", "ring_hijack": True}, {"product_id": "1", "ring_hijack": False}]
    assert compare_runs(a, b)["diff"] == pytest.approx(0.5)
