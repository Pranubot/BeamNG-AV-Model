import numpy as np
import pytest

from avmap.stereo import forward_offset


def synthetic(dz, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    u = rng.uniform(-640, 640, n)
    z = rng.uniform(3, 80, n)
    err = -u * dz / z + rng.normal(0, 0.5, n)
    return err, u, z


@pytest.mark.parametrize("dz", [0.0, 0.3, -0.12])
def test_forward_offset_recovers_displacement(dz):
    assert forward_offset(*synthetic(dz)) == pytest.approx(dz, abs=0.01)


def test_forward_offset_ignores_constant_disparity_bias():
    # A constant offset is a calibration issue, not timing: it must not read as dz.
    err, u, z = synthetic(0.0)
    assert forward_offset(err + 1.5, u, z) == pytest.approx(0.0, abs=0.02)
