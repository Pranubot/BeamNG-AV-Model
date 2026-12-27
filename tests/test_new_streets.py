import json

import numpy as np

from avmap import config as cfg
from avmap.area import Area
from avmap.level import _loads_lenient, points_in_polygon


def test_map_files_without_line_end_commas_load():
    raw = b'{\r\n "segments" : {\r\n  // a comment\r\n  "a" : {\r\n   "nodes" : ["x", "y"],\r\n   "drivability" : 1,\r\n' \
          b'  }\r\n  "b" : {\r\n   "nodes" : ["y",\r\n    "z"]\r\n   "oneWay" : true\r\n  }\r\n }\r\n}'
    seg = _loads_lenient(raw)["segments"]
    assert seg == {"a": {"nodes": ["x", "y"], "drivability": 1}, "b": {"nodes": ["y", "z"], "oneWay": True}}
    plain = {"a": [1, 2, {"b": "c"}], "d": None}
    assert _loads_lenient(json.dumps(plain, indent=1).encode()) == plain


def test_new_streets_are_for_training_only_and_far_from_belasco():
    fence = Area.load("belasco_city").geofence
    edge = np.vstack([np.linspace(a, b, 100) for a, b in zip(fence, np.roll(fence, -1, 0))])
    sets = sorted(cfg.ROUTES_DIR.glob("new_*"))
    assert sets
    for d in sets:
        for f in d.glob("*_*.json"):
            r = json.loads(f.read_text(encoding="utf-8"))
            assert r["split"] == "train" and f.stem.startswith("train_")
            if r["level"] != "west_coast_usa":
                continue
            xy = np.asarray(r["points"])[:, :2]
            assert not points_in_polygon(xy, fence).any()
            assert min(np.hypot(*(edge - p).T).min() for p in xy[::5]) > 200
