"""The AI's own line from its recordings (tools.add_ai_line)."""

import numpy as np
import pandas as pd

from tools.add_ai_line import ai_line


def rec(lateral, phase="clean"):
    s = np.arange(0.0, 50.0)
    return pd.DataFrame({"progress_m": s, "lateral_m": np.full(50, float(lateral)), "phase": phase})


def test_disturbed_frames_do_not_shape_the_line():
    pushed = rec(2.0)
    pushed.loc[20:30, "lateral_m"] = 9.0
    pushed.loc[20:30, "phase"] = "recovery"
    line = ai_line([pushed, rec(2.2)], np.arange(0.0, 50.0))
    assert abs(line[25] - 2.2) < 1e-6 and abs(line[5] - 2.1) < 1e-6


def test_a_stretch_without_undisturbed_frames_is_bridged():
    t = rec(1.0)
    t.loc[20:30, "phase"] = "recovery"
    assert np.allclose(ai_line([t], np.arange(0.0, 50.0)), 1.0)
