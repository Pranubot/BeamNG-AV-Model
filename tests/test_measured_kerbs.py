import json

import numpy as np

from avmap import config as cfg
from tools.add_road_edges import MEASURED_KERBS, with_measured_kerbs


def test_a_measured_kerb_widens_only_its_own_stretch_and_never_narrows():
    edge = np.r_[np.full(20, 4.0), np.full(20, 9.0)]
    out = with_measured_kerbs(edge, "stage1_cov/val_03", 2.0)  # 0-60 m, kerb at 8.0
    assert (out[:20] == 7.5).all() and (out[20:] == 9.0).all() and (edge[:20] == 4.0).all()
    assert (with_measured_kerbs(edge, "stage1_cov/test_01", 2.0) == edge).all()


def test_the_route_files_carry_the_measured_kerbs():
    for route, spans in MEASURED_KERBS.items():
        raw = json.loads((cfg.ROUTES_DIR / f"{route}.json").read_text(encoding="utf-8"))
        edge = np.array(raw["right_edge_m"])
        assert np.allclose(with_measured_kerbs(edge, route, raw["spacing_m"]), edge, atol=2e-3)
