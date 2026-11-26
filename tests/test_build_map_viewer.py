import base64

import numpy as np

from tools.build_map_viewer import encode_parts


def decode(blob: str, n: int):
    raw = base64.b64decode(blob)
    return np.frombuffer(raw[:n * 6], "<u2").reshape(n, 3), np.frombuffer(raw[n * 6:], np.uint8).reshape(n, 3)


def test_encode_parts_splits_a_cloud_and_round_trips():
    # Artifact text files are capped at 16 MB, so big layers are written in parts.
    q = np.arange(30, dtype="<u2").reshape(10, 3)
    c = (np.arange(30) * 7 % 256).astype(np.uint8).reshape(10, 3)
    parts = encode_parts(q, c, max_points=4)
    assert [n for _, n in parts] == [4, 4, 2]
    qs, cs = zip(*(decode(b, n) for b, n in parts))
    assert (np.concatenate(qs) == q).all() and (np.concatenate(cs) == c).all()


def test_encode_parts_keeps_a_small_cloud_whole():
    q = np.zeros((5, 3), "<u2")
    c = np.zeros((5, 3), np.uint8)
    assert [n for _, n in encode_parts(q, c, max_points=100)] == [5]
