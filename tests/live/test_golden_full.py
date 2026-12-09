"""Full golden run of the live tracker (a growing .ts paced at real time, ~170 s) checked from its run folder.

Make the folders (about 3 min each, nothing else heavy running):
  uv run python scripts/live_golden_run.py --out $DATA/live_track/run_golden_reg --reg golden --final   # equality + final pass
  uv run python scripts/live_golden_run.py --out $DATA/live_track/run_plate --reg plate                 # own registration
Tests skip when a folder is absent. Numbers printed here are quoted in docs/measurements/2026-12-08-live-tracker.md.
"""
from __future__ import annotations

import json
import shutil

import pytest

from beekeeper.live_compare import bytes_equal, delays, per_robot, provisional_vs_final, read_lines
from beekeeper.live_detect import det_equal
from live_common import DATA, GOLD, SHIFT, load

REG = DATA / "live_track/run_golden_reg"
PLATE = DATA / "live_track/run_plate"
need_reg = pytest.mark.skipif(not (REG / "final/tracks.json").exists(), reason="run_golden_reg (with --final) absent")
need_plate = pytest.mark.skipif(not (PLATE / "result.json").exists(), reason="run_plate absent")


@need_reg
def test_live_detections_equal_batch_det_json():
    live = json.loads((REG / "det.json").read_text())["samples"]
    ok, why = det_equal(live, load("det.json")["samples"], SHIFT)
    assert ok, why
    assert len(live) == 1616


@need_reg
def test_live_people_equal_batch_people_json():
    assert json.loads((REG / "people.json").read_text())["samples"] == load("people.json")["samples"]


@need_reg
def test_det_equality_can_fail_on_one_box(tmp_path):
    live = json.loads((REG / "det.json").read_text())["samples"]
    live[800]["dets"][0]["box"][2] += 0.1
    ok, why = det_equal(live, load("det.json")["samples"], SHIFT)
    assert not ok and "sample 800" in why


@need_reg
def test_final_pass_reused_live_detections_and_equals_batch_tracks_bytes():
    fp = json.loads((REG / "final_pass.json").read_text())["summary"]["final_pass"]
    assert fp["reused_detections"] is True and fp["reused_people"] is True
    ok, why = bytes_equal(REG / "final/tracks.json", GOLD / "tracks.json")
    print("final tracks.json vs batch:", why)
    assert ok, why
    ok, why = bytes_equal(REG / "final/tracks_solver.json", GOLD / "tracks_solver.json")
    assert ok, why
    assert json.loads((REG / "final/people.json").read_text())["samples"] == load("people.json")["samples"]


@need_reg
def test_byte_equality_can_fail(tmp_path):
    p = tmp_path / "tracks.json"
    shutil.copy(REG / "final/tracks.json", p)
    d = json.loads(p.read_text())
    tm = next(iter(d["tracks"]))
    d["tracks"][tm][500]["x_in"] += 0.01
    p.write_text(json.dumps(d))
    ok, _ = bytes_equal(p, GOLD / "tracks.json")
    assert not ok


@need_plate
def test_plate_run_provisional_vs_final_and_delay():
    pos = read_lines(PLATE / "live.jsonl")
    fin = load("tracks.json")["tracks"]
    rows = provisional_vs_final(pos, fin)
    late = [r for r in rows if r["t_from"] >= 40 and r["n_team"]]
    for r in rows:
        print(r)
    print(per_robot(pos, fin))
    assert late and all(r["same_identity"] >= 0.97 for r in late)
    assert all(r["median_in"] < 1.0 for r in late)
    d = delays(pos, json.loads((PLATE / "packets.json").read_text()), json.loads((PLATE / "grow_log.json").read_text()))
    steady = sorted(r["total"] for r in d["rows"] if r["t"] >= 40)
    print("delay", d["all"], "steady median", steady[len(steady) // 2], "p95", steady[int(0.95 * (len(steady) - 1))])
    assert steady[len(steady) // 2] < 4.0


PLATE_WIN = DATA / "live_track/run_plate_window30"


def _steady_delay_bins(run):
    pos = read_lines(run / "live.jsonl")
    d = delays(pos, json.loads((run / "packets.json").read_text()), json.loads((run / "grow_log.json").read_text()))
    bins = {}
    for r in d["rows"]:
        bins.setdefault(int(r["t"] // 20) * 20, []).append(r["total"])
    return {k: sorted(v)[len(v) // 2] for k, v in bins.items() if len(v) >= 100}


@pytest.mark.skipif(not (PLATE_WIN / "result.json").exists(), reason="run_plate_window30 absent")
def test_windowed_run_quality_and_delay_does_not_grow():
    """Windowed rolling solve (live_window, 30 s; run: live_golden_run.py --reg plate --window-s 30). Same identity and
    distance bar as the full-solve run, and the steady delay must not grow: the 140-160 s bin median at most the
    40-60 s bin median + 0.5 s (the full-solve run_plate grows 2.87 -> 3.85 s and fails this bar)."""
    pos = read_lines(PLATE_WIN / "live.jsonl")
    rows = provisional_vs_final(pos, load("tracks.json")["tracks"])
    late = [r for r in rows if r["t_from"] >= 40 and r["n_team"]]
    assert late and all(r["same_identity"] >= 0.97 for r in late)
    assert all(r["median_in"] < 1.0 for r in late)
    b = _steady_delay_bins(PLATE_WIN)
    print("windowed delay medians by bin", b)
    assert b[140] <= b[40] + 0.5
    modes = [e.get("mode") for e in pos if e.get("kind") == "solve"]
    assert modes.count("window") >= 50


@need_plate
def test_delay_growth_bar_fails_on_full_solve_run():
    b = _steady_delay_bins(PLATE)
    assert not (b[140] <= b[40] + 0.5)
