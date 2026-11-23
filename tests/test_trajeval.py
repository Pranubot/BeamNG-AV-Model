import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from avmap.trajeval import associate, load_tum, relative_drift, umeyama


def ring(n=400, radius=100.0, climb=40.0):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([radius * np.cos(a), radius * np.sin(a), climb * np.sin(a / 2)])


@pytest.mark.parametrize("with_scale", [False, True])
def test_umeyama_recovers_rigid_and_similarity_transforms(with_scale):
    gt = ring()
    r = Rotation.from_euler("xyz", [10, -20, 75], degrees=True).as_matrix()
    s_true = 0.7 if with_scale else 1.0
    est = (gt - [5, 1, 2]) @ r.T * s_true  # est = s * R (gt - c)
    s, rot, t = umeyama(est, gt, with_scale)
    aligned = s * est @ rot.T + t
    np.testing.assert_allclose(aligned, gt, atol=1e-8)
    assert s == pytest.approx(1 / s_true)


def test_associate_matches_timestamps_and_drops_untracked():
    t_gt = np.round(np.arange(0, 10, 0.1), 3)
    t_est = np.array([0.0, 0.3, 0.35, 5.0, 12.0])  # 0.35 between GT samples, 12.0 past the end
    i_est, i_gt = associate(t_est, t_gt, tol=1e-3)
    assert i_est.tolist() == [0, 1, 3] and t_gt[i_gt].tolist() == [0.0, 0.3, 5.0]


def test_relative_drift_per_distance():
    gt = np.column_stack([np.arange(0, 301.0), np.zeros(301), np.zeros(301)])  # 300 m straight
    est = gt.copy()
    est[:, 1] = 0.01 * gt[:, 0]  # 1 m lateral error per 100 m
    drift = relative_drift(est, gt, seg_m=100.0)
    assert drift == pytest.approx(1.0, rel=1e-3)  # % of distance


def test_load_tum_skips_comments(tmp_path):
    p = tmp_path / "t.tum"
    p.write_text("# header\n1.0 1 2 3 0 0 0 1\n1.1 4 5 6 0 0 0 1\n")
    t, xyz, q = load_tum(p)
    assert t.tolist() == [1.0, 1.1] and xyz[1].tolist() == [4, 5, 6] and q.shape == (2, 4)
