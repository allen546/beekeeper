"""Golden tests for the hidden-robot pass on the 6 robot_tracker dev clips (tracker plan steps 1 and 3).

Inputs: tests/data/track/<match>/{det,tracks,people}.json.gz and field.json (for the occluder guess), copied from work/matches/<match>/ on 2026-12-06
(tracks.json = solver output before the hidden pass; people.json from scripts/track/run_people.py, yolo11n).
Cases: data/track/error_cases.jsonl (ids in the test names). Truth comes from Allen's replay review and
Claude's frame reads, as each row says.

Each case is checked twice: it must FAIL on the solver output (the error is real in the data) and PASS after
`apply_hidden`. Fault cases at the end show that removing a rule breaks its case.
Not covered: C1 (no known true position at 89.5 s), D2 (no time recorded), E1 (separate task).
"""
from __future__ import annotations

import gzip
import json
import math
from functools import lru_cache
from pathlib import Path

import pytest

from ftc_stats.track import hidden
from ftc_stats.track.hidden import apply_hidden

DATA = Path(__file__).resolve().parents[1] / "data" / "track"


@lru_cache(maxsize=None)
def load(match: str):
    rd = lambda f: json.loads(gzip.decompress((DATA / match / f"{f}.json.gz").read_bytes()))
    return rd("det"), rd("tracks"), rd("people")


@lru_cache(maxsize=None)
def floor_fn(match: str):
    from ftc_stats.track.occluder import floor_fn as make
    return make(json.loads((DATA / match / "field.json").read_text()))


def run(match: str, occluders: bool = True):
    det, tr, pp = load(match)
    return apply_hidden(tr["tracks"], det["samples"], pp["samples"], floor_of=floor_fn(match) if occluders else None)


def raw(match: str):
    return load(match)[1]["tracks"], []


def sample_times(match: str, t0: float, t1: float) -> list[float]:
    return [round(s["t"], 4) for s in load(match)[0]["samples"] if t0 < s["t"] < t1]


def seg_dist(p, a, b) -> float:
    ax, ay, bx, by = *a, *b
    dx, dy = bx - ax, by - ay
    u = 0.0 if dx == dy == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(p[0] - (ax + u * dx), p[1] - (ay + u * dy))


def check_hidden_span(tracks, match, team, t0, t1, *, behind=None, near=None, tol_in=12.0, min_share=1.0):
    """Every sample in (t0, t1) has a hidden row for team; optional container name and position check."""
    by_t = {round(r["t"], 4): r for r in tracks[team]}
    ts = sample_times(match, t0 + 0.15, t1 - 0.15)
    rows = [by_t.get(t) for t in ts]
    hid = [r for r in rows if r is not None and r.get("src") == "hidden"]
    assert len(hid) >= min_share * len(ts), f"{team}: {len(hid)} hidden rows of {len(ts)} samples in {t0}-{t1} s"
    if behind is not None:
        names = {r["hidden_behind"] for r in hid}
        assert behind in names, f"{team}: hidden behind {names}, expected {behind}"
    if near is not None:
        bad = [r for r in hid if seg_dist((r["x_in"], r["y_in"]), *near) > tol_in]
        assert not bad, f"{team}: {len(bad)} rows farther than {tol_in} in from {near}, e.g. {bad[0]['t']} ({bad[0]['x_in']}, {bad[0]['y_in']})"
    assert all(r["err_in"] >= 9.0 for r in hid)


CASES = {
    # id: (match, check)
    "A1": ("USMITEQ-Q041", lambda tr: check_hidden_span(tr, "USMITEQ-Q041", "13684", 24.9, 35.4, behind="23581",
                                                        near=((52.8, -25.7), (60.4, -47.1)))),
    "A2": ("USMITEQ-Q041", lambda tr: check_hidden_span(tr, "USMITEQ-Q041", "10016", 158.06, 160.5,
                                                        near=((-55.6, 45.7), (-55.6, 45.7)))),
    "A3": ("USWABAM2-Q007", lambda tr: check_hidden_span(tr, "USWABAM2-Q007", "36558", 20.4, 38.6, behind="6220",
                                                         near=((60.3, -10.6), (60.0, -7.6)), tol_in=6.0)),
    "A4": ("CNHAQ1-Q033", lambda tr: check_hidden_span(tr, "CNHAQ1-Q033", "36911", 28.1, 34.7)),
    "A5": ("CNHAQ2-Q019", lambda tr: check_hidden_span(tr, "CNHAQ2-Q019", "23687", 156.9, 160.5, behind="19913",
                                                       near=((-60.3, 50.1), (-60.3, 50.1)))),
    "B1": ("USMITEQ-Q039", lambda tr: check_hidden_span(tr, "USMITEQ-Q039", "32254", 12.1, 21.7, behind="person")),
}


def check_c3(tr):
    """C2, C3, D1: 36911 sits dead under the red hive from 144.8 s to the end (Allen, 2026-12-06)."""
    hive = (-16.9, 28.1)  # its last seen floor point, 144.8 s
    rows = [r for r in tr["36911"] if 145.0 <= r["t"] <= 160.5]
    far = [r for r in rows if math.hypot(r["x_in"] - hive[0], r["y_in"] - hive[1]) > 15.0]
    assert not far, f"{len(far)} rows of 36911 off the hive spot, e.g. {far[0]['t']} {far[0]['src']} ({far[0]['x_in']}, {far[0]['y_in']})"
    assert len(rows) >= len(sample_times("CNHAQ1-Q033", 145.0, 160.5)) - 1


CASES["C3"] = ("CNHAQ1-Q033", check_c3)


@pytest.mark.parametrize("cid", sorted(CASES))
def test_case_fails_on_solver_output(cid):
    match, check = CASES[cid]
    with pytest.raises(AssertionError):
        check(raw(match)[0])


@pytest.mark.parametrize("cid", sorted(CASES))
def test_case_passes_after_hidden_pass(cid):
    match, check = CASES[cid]
    check(run(match)[0])


DEV = ["CNHAQ2-Q007", "USMITEQ-Q041", "USWABAM2-Q007", "CNHAQ1-Q033", "CNHAQ2-Q019", "USMITEQ-Q039"]


@pytest.mark.parametrize("match", DEV)
def test_seen_rows_kept_except_logged_drops(match):
    """Identity unchanged: every solver seen row is kept, unless the log drops it; drops only in the C3 case."""
    tr_in = load(match)[1]["tracks"]
    out, log = run(match)
    drops = {(l["team"], l["t"]) for l in log if l["action"] == "drop_seen"}
    for tm, rows in tr_in.items():
        kept = {round(r["t"], 4): r for r in out[tm] if r["src"] in ("det", "snap")}
        for r in rows:
            if r["src"] in ("det", "snap"):
                t = round(r["t"], 4)
                assert t in kept or (tm, t) in drops
                if t in kept:
                    assert kept[t] == r
    if match == "CNHAQ1-Q033":
        assert {tm for tm, _ in drops} == {"36911"} and min(t for _, t in drops) >= 147.7
    else:
        assert not drops


# Fault cases: each rule removed breaks its case.

def test_fault_no_conflict_rule_breaks_c3(monkeypatch):
    monkeypatch.setattr(hidden, "CONFLICT_IN", 1e9)
    with pytest.raises(AssertionError):
        check_c3(run("CNHAQ1-Q033")[0])


def test_fault_no_union_cover_breaks_b1(monkeypatch):
    monkeypatch.setattr(hidden, "union_cover", lambda inner, outers, n=12: max((hidden.box_cover(inner, o) for o in outers), default=0.0))
    with pytest.raises(AssertionError):
        CASES["B1"][1](run("USMITEQ-Q039")[0])


def test_image_separation_guard_keeps_an_overlapping_row(monkeypatch):
    """A far floor point with an overlapping box is not a conflict (31913-like: floor jump from re-anchoring).
    Synthetic: the unused box has no floor point, so only the image-overlap guard can keep the row."""
    times = [round(0.1 * k, 4) for k in range(0, 30)]
    a_box = [100, 100, 160, 160]
    rows = [_row(t, 0, 0, a_box) for t in times if t <= 1.0] + [_row(t, 40, 0, [110, 100, 170, 160]) for t in times if t >= 1.5]
    dets = [{"t": t, "dets": [{"box": [95, 95, 165, 165], "conf": 0.8, "tag": "merged"}]} for t in times]
    _, log = apply_hidden({"1": rows}, dets, [])
    assert not [l for l in log if l["action"] == "drop_seen"]
    monkeypatch.setattr(hidden, "CONFLICT_MAX_IOU", 1.1)
    _, log = apply_hidden({"1": rows}, dets, [])
    assert [l for l in log if l["action"] == "drop_seen"]


def test_fault_cover_off_breaks_a3(monkeypatch):
    monkeypatch.setattr(hidden, "COVER_MIN", 1.01)
    with pytest.raises(AssertionError):
        CASES["A3"][1](run("USWABAM2-Q007")[0])


# Unit cases on synthetic rows.

def _row(t, x, y, box, src="det", team="1"):
    return {"t": t, "team": team, "alliance": "red", "x_in": x, "y_in": y, "box": box, "conf": 0.9 if src != "bridge" else 0.0, "src": src}


def test_unit_tail_hold_and_no_container_gap():
    times = [round(0.1 * k, 4) for k in range(0, 60)]
    front = [10, 10, 60, 60]
    back = [20, 5, 50, 40]  # mostly inside front, bottom higher
    tracks = {
        "1": [_row(t, 0, 0, back, team="1") for t in times if t <= 1.0],
        "2": [_row(t, 0, -10, front, team="2") for t in times],
        "3": [_row(t, 50, 50, [300, 300, 340, 340], team="3") for t in times if t <= 1.0 or t >= 4.0],
    }
    dets = [{"t": t, "dets": []} for t in times]
    out, log = apply_hidden(tracks, dets, [])
    tail = [r for r in out["1"] if r["t"] > 1.0]
    assert tail and all(r["src"] == "hidden" and r["hidden_behind"] == "2" and (r["x_in"], r["y_in"]) == (0, 0) for r in tail)
    assert tail[-1]["t"] == times[-1]
    # robot 3: no container; a 3 s gap (<= solve.MAX_HOLD_S) gets bridge rows, as the solver writes them
    gap = [r for r in out["3"] if 1.0 < r["t"] < 4.0]
    assert len(gap) == 29 and all(r["src"] == "bridge" for r in gap)


def test_unit_depth_rule_rejects_far_container():
    times = [round(0.1 * k, 4) for k in range(0, 30)]
    near_box = [20, 50, 50, 90]
    far_person = [10, 0, 60, 70]  # covers the robot, but its bottom is higher: it stands behind
    tracks = {"1": [_row(t, 0, 0, near_box) for t in times if t <= 1.0]}
    out, _ = apply_hidden(tracks, [{"t": t, "dets": []} for t in times], [{"t": t, "boxes": [far_person + [0.9]]} for t in times])
    assert not [r for r in out["1"] if r["src"] == "hidden"]


def test_unit_fast_gap_is_not_filled_by_a_line():
    times = [round(0.1 * k, 4) for k in range(0, 30)]
    tracks = {"1": [_row(0.0, 0, 0, [0, 0, 10, 10]), _row(0.1, 0, 0, [0, 0, 10, 10]),
                    _row(0.2, 1, 0, [0, 0, 10, 10], src="bridge"), _row(1.1, 100, 0, [500, 0, 510, 10])]}
    out, _ = apply_hidden(tracks, [{"t": t, "dets": []} for t in times], [])
    assert [r["src"] for r in out["1"]] == ["det", "det", "det"]  # 110 in/s: the solver's bridge row is removed


def test_park_is_manual_for_a_robot_hidden_at_the_end():
    """A5: 23687 hidden behind 19913 at the end; its TELEOP PARK must be manual, not a guess (plan step 3)."""
    from ftc_stats.events.detect_events import detect_leave_and_park

    tr = load("CNHAQ2-Q019")[1]
    before = detect_leave_and_park(tr["tracks"], alliance_left=tr["alliance_left"])
    after = detect_leave_and_park(run("CNHAQ2-Q019")[0], alliance_left=tr["alliance_left"])
    assert before["23687"]["teleop_park"] in (True, False)
    assert after["23687"]["teleop_park"] is None and after["23687"]["teleop_park_status"] == "manual"
    assert "19913" in after["23687"]["teleop_park_reason"]


def test_fill_rows_carry_growing_error():
    """CNHAQ1-Q033 32008, 73.9-76.2 s: moved unseen behind 36911 (Allen); the fill must say it is an estimate."""
    out, _ = run("CNHAQ1-Q033")
    gap = [r for r in out["32008"] if 73.95 < r["t"] < 76.15]
    assert gap and all(r["src"] in ("bridge", "hidden") and r["err_in"] >= 9.0 for r in gap)
    mid = min(gap, key=lambda r: abs(r["t"] - 75.05))
    assert mid["src"] != "bridge" or mid["err_in"] >= 9.0 + hidden.FILL_ERR_IN_S * 1.0
    raw_gap = [r for r in raw("CNHAQ1-Q033")[0]["32008"] if 73.95 < r["t"] < 76.15]
    assert all("err_in" not in r for r in raw_gap)  # the solver output had no error on fills


# Occluder guess (track/occluder.py): Allen's replay review of CNHAQ1-Q033, 2026-12-06.

def behind_share(tracks, team, t0, t1, occ):
    rows = [r for r in tracks[team] if t0 <= r["t"] <= t1]
    return sum(1 for r in rows if r.get("hidden_behind") == occ) / max(len(rows), 1), rows


OCC_CASES = {
    # 32008 moved unseen behind 36911 (clock 1:23)
    "32008_behind_36911": lambda tr: behind_share(tr, "32008", 74.05, 74.85, "36911")[0] >= 0.8,
    # 38080 moved right to 37505 (clock 1:14); its fill box stayed left of the post
    "38080_right_to_37505": lambda tr: all(r["x_in"] >= 30.0 for r in behind_share(tr, "38080", 84.2, 84.8, "37505")[1]),
    # 36911 moved right with 32008 towards the near-right corner (clock 1:09)
    "36911_with_32008": lambda tr: behind_share(tr, "36911", 88.5, 89.9, "32008")[0] >= 0.8
                                    and all(r["x_in"] >= 40.0 for r in tr["36911"] if 89.3 <= r["t"] <= 89.9),
}


@pytest.mark.parametrize("cid", sorted(OCC_CASES))
def test_occluder_case_fails_without_and_passes_with_the_guess(cid):
    assert not OCC_CASES[cid](raw("CNHAQ1-Q033")[0])
    assert not OCC_CASES[cid](run("CNHAQ1-Q033", occluders=False)[0])
    assert OCC_CASES[cid](run("CNHAQ1-Q033")[0])


def test_fault_no_reach_breaks_occluder_cases(monkeypatch):
    from ftc_stats.track import occluder
    monkeypatch.setattr(occluder, "REACH_IN_S", 0.0)
    out = run("CNHAQ1-Q033")[0]
    assert not any(OCC_CASES[c](out) for c in OCC_CASES)


def test_unit_ambiguous_occluders_give_no_guess():
    from ftc_stats.track import occluder
    a = {"t": 0.0, "x_in": 0.0, "y_in": 0.0, "box": [100, 100, 140, 140]}
    occs = [{"behind": "2", "box": [150, 90, 200, 160]}, {"behind": "3", "box": [40, 90, 95, 160]}]  # equal moves
    floor = lambda b: {"fx": 0.0, "fy": 0.0, "ew": 40.0}
    assert occluder.guess(a, None, 1.0, occs, floor, hidden.box_cover, 0.5) is None
    assert occluder.guess(a, None, 1.0, occs[:1], floor, hidden.box_cover, 0.5)["behind"] == "2"


def test_hidden_box_stays_covered_usmiteq_q045_21363():
    """USMITEQ-Q045 21363, 120.2-125.4 s: behind the referee; the line fill drifted onto open floor (Allen, 2026-12-06).
    Every estimated box of 21363 in the span must be covered >= COVER_MIN by person boxes and other robots' seen
    boxes (union)."""
    det, tr, pp = load("USMITEQ-Q045")
    cover = {round(s["t"], 4): [b[:4] for b in s["boxes"]] for s in pp["samples"]}
    for tm, rows in tr["tracks"].items():
        for r in rows:
            if tm != "21363" and r["src"] in ("det", "snap"):
                cover.setdefault(round(r["t"], 4), []).append(r["box"])

    def uncovered(tracks):
        rows = [r for r in tracks["21363"] if 121.0 <= r["t"] <= 125.3]
        assert rows
        return [r for r in rows if hidden.union_cover(r["box"], cover.get(round(r["t"], 4), [])) < hidden.COVER_MIN]

    assert uncovered(tr["tracks"])  # solver fill: boxes on open floor
    assert not uncovered(run("USMITEQ-Q045")[0])
