"""Models that drive together (avtrain.policy.TeamPolicy)."""

import numpy as np
import pytest
import torch

from avtrain.model import DrivingNet
from avtrain.policy import Policy, TeamPolicy
from avtrain.routeshape import SHAPE_AT_M

WINDOWS = {"approach_m": 15.0, "exit_m": 15.0}


def _model(path, seed, windows=WINDOWS, **kw):
    torch.manual_seed(seed)
    net = DrivingNet(pretrained=False, head="path", use_speed=False, **kw)
    torch.save({"model": net.state_dict(), "config": {"target": "path", "use_speed": False,
                                                      "command_windows": windows, **kw}}, path)
    return path


def test_a_team_follows_the_average_plan_of_its_models(tmp_path):
    a = _model(tmp_path / "a.pt", 0)
    b = _model(tmp_path / "b.pt", 1, use_route=True, route_shape=True)  # one with route input, one without
    img = np.random.default_rng(0).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    given = ("left", 8.0, 0.5, np.full((1, len(SHAPE_AT_M)), 0.3, np.float32))
    (pa, va), (pb, vb) = (Policy(m, device="cpu").predict_path(img, *given) for m in (a, b))
    team = TeamPolicy([a, b], device="cpu")
    path, speed = team.predict_path(img, *given)
    assert not np.allclose(pa, pb)
    assert np.allclose(path, (pa + pb) / 2, atol=1e-5) and np.isclose(speed, (va + vb) / 2)
    team.reset()
    act = team.act(img, 5.0, "left", 0.1, 8.0, given[3])
    assert np.allclose(act["path_mid"], path[len(path) // 2 - 1], atol=0.006)
    assert np.allclose(team.last["path"], path)
    alone = TeamPolicy([a], device="cpu").predict_path(img, *given)
    assert np.allclose(alone[0], pa)


def test_models_trained_on_different_command_windows_cannot_drive_together(tmp_path):
    a = _model(tmp_path / "a.pt", 0)
    b = _model(tmp_path / "b.pt", 1, windows={"approach_m": 30.0, "exit_m": 15.0})
    with pytest.raises(ValueError):
        TeamPolicy([a, b], device="cpu")
