import json

from tools.maneuvers import score_run, table


def write_run(run_dir, routes):
    # routes: {route_id: (termination, [(command, lateral_m), ...])}, one frame per metre
    run_dir.mkdir(parents=True)
    summary = {"routes": [{"route_id": rid, "termination": term} for rid, (term, _) in routes.items()]}
    (run_dir / "summary.json").write_text(json.dumps(summary))
    for rid, (_, frames) in routes.items():
        lines = [json.dumps({"command": cmd, "lateral_m": lat, "lane_target_m": 0.0, "progress_m": float(i)})
                 for i, (cmd, lat) in enumerate(frames)]
        (run_dir / f"{rid}.jsonl").write_text("\n".join(lines))


def test_turns_count_as_completed_only_if_the_drive_went_past_them(tmp_path):
    write_run(tmp_path / "run", {
        # arrived: both turns completed
        "a": ("arrived", [("follow_lane", 0.1)] * 5 + [("right", 0.5)] * 3 + [("follow_lane", 0.1)] * 2
              + [("left", 0.2)] * 2 + [("follow_lane", 0.0)] * 2),
        # failed mid right turn: the first right was completed, the second was not
        "b": ("off_route", [("right", 0.4)] * 2 + [("follow_lane", 0.0)] * 3 + [("right", 3.0)] * 4),
        # failed on a straight road
        "c": ("left_road", [("follow_lane", 2.0)] * 3),
    })
    s = score_run(tmp_path / "run")
    assert (s["right"]["started"], s["right"]["completed"]) == (3, 2)
    assert (s["left"]["started"], s["left"]["completed"]) == (1, 1)
    assert s["right"]["failures"] == {"off_route": 1} and s["follow_lane"]["failures"] == {"left_road": 1}
    assert s["straight"]["started"] == 0 and s["straight"]["lane_error_mean_m"] is None
    assert abs(s["left"]["lane_error_mean_m"] - 0.2) < 1e-9
    assert s["right"]["distance_m"] == 3 + 2 + 4 - 1  # first frame of a log adds no distance


def test_the_table_puts_runs_side_by_side(tmp_path):
    write_run(tmp_path / "base", {"a": ("off_route", [("right", 3.0)] * 3)})
    write_run(tmp_path / "p3", {"a": ("arrived", [("right", 0.3)] * 3)})
    text = table({"base": score_run(tmp_path / "base"), "p3": score_run(tmp_path / "p3")})
    right = text.splitlines()[text.splitlines().index(next(l for l in text.splitlines() if l.startswith("right"))) + 1]
    assert "0/1 (0%)" in right and "1/1 (100%)" in right
