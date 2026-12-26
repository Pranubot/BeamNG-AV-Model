import numpy as np
import pandas as pd

from tools.rejudge_recoveries import OUTCOME, back_on_line, rejudge


def _tel(gap):
    n = len(gap)
    ref = np.sin(np.arange(n) / 10) * 3  # the reference itself swings 3 m, as in a turn
    phase = ["clean"] * 5 + ["perturbation"] * 5 + ["recovery"] * (n - 10)
    reasons = [[] for _ in range(5)] + [["perturbation"] for _ in range(5)] + [["recovery_failed"] for _ in range(n - 10)]
    reasons[-1] = ["recovery_failed", "collision"]
    return ref, pd.DataFrame({"frame": range(n), "progress_m": np.arange(n, dtype=float), "lateral_m": ref + gap,
                              "phase": phase, "perturbation_id": [np.nan] * 5 + [0.0] * (n - 5),
                              "exclusion_reasons": reasons, "label_valid": [not r for r in reasons], "keep": 0})


EVENT = [{"pid": 0, "start_frame": 5, "end_frame": 9, "outcome": "timeout"}]


def test_a_car_back_on_the_reference_line_counts_as_recovered():
    gap = np.r_[np.zeros(5), np.full(15, 1.5), np.zeros(20)]
    ref, tel = _tel(gap)
    new, ev = rejudge(tel, EVENT, np.arange(40.0), ref)
    assert ev[0]["outcome"] == OUTCOME and EVENT[0]["outcome"] == "timeout"
    assert new["label_valid"].tolist() == [True] * 5 + [False] * 5 + [True] * 29 + [False]  # collision stays out
    assert not tel["label_valid"].iloc[20]


def test_a_car_that_stays_off_the_line_still_failed():
    ref, tel = _tel(np.r_[np.zeros(5), np.full(35, 1.5)])
    new, ev = rejudge(tel, EVENT, np.arange(40.0), ref)
    assert ev[0]["outcome"] == "timeout" and new["label_valid"].sum() == 5


def test_back_on_line_needs_an_unbroken_stretch_with_a_reference():
    s = np.arange(12.0)
    assert back_on_line(s, np.zeros(12))
    assert not back_on_line(s, np.r_[np.zeros(6), 1.0, np.zeros(5)])
    assert not back_on_line(s, np.full(12, np.nan))
