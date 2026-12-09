"""Windowed rolling solve (live_window) on recorded detections of CNHAQ2-Q007 (tests/data/track, no models, no signs).

Each test can fail for the error it targets: the prefix must be the previous solve's rows; identity must follow the
previous solve (swapping the partners in `prev` must swap them in the output: without the relabel step the output
would not depend on `prev`); the window must be bounded; missing seeds must raise NoWindow, never guess.
"""
from __future__ import annotations

import copy
import gzip
import json
import math
from pathlib import Path

import pytest

from beekeeper.live_solve import solve_chain
from beekeeper.live_window import NoWindow, find_seeds, solve_window
from ftc_stats.track.solve import clean_dets

D = Path(__file__).parent / "data/track/CNHAQ2-Q007"
T_PREV, T_NOW, W = 60.0, 62.0, 30.0


def _gz(name):
    return json.load(gzip.open(D / name))


@pytest.fixture(scope="module")
def data():
    det, ppl = _gz("det.json.gz")["samples"], _gz("people.json.gz")["samples"]
    teams = _gz("tracks.json.gz")["teams"]
    reg = json.loads((D / "field.json").read_text())
    upto = lambda ss, t: [s for s in ss if s["t"] <= t + 1e-6]  # noqa: E731
    prev = solve_chain(upto(det, T_PREV), upto(ppl, T_PREV), teams, reg, None)
    return {"det": upto(det, T_NOW), "ppl": upto(ppl, T_NOW), "teams": teams, "reg": reg, "prev": prev}


@pytest.fixture(scope="module")
def win(data):
    return solve_window(data["det"], data["ppl"], data["teams"], data["reg"], None, data["prev"], W)


def test_seed_time_in_search_range_and_window_bounded(win):
    t_seed = win["window"]["t_seed"]
    assert T_NOW - W - 10.0 - 1e-6 <= t_seed <= T_NOW - W + 1e-6
    assert win["window"]["n_samples"] <= (T_NOW - t_seed) * 12.5 + 2


def test_prefix_is_previous_rows_and_window_reaches_now(data, win):
    cut = round(win["window"]["t_seed"], 4)
    for tm, rows in win["tracks"].items():
        before = [r for r in rows if round(r["t"], 4) < cut]
        assert before == [r for r in data["prev"]["tracks"][tm] if round(r["t"], 4) < cut]
        assert max(r["t"] for r in rows) >= T_NOW - 0.2
        ts = [r["t"] for r in rows]
        assert ts == sorted(ts) and len(ts) == len(set(ts))


def test_window_positions_close_to_full_solve_on_overlap(data, win):
    """Same robots, same places on the overlap (identity-free: nearest robot of the full solve at the same t)."""
    full = solve_chain(data["det"], data["ppl"], data["teams"], data["reg"], None)
    at = {}
    for rows in full["tracks"].values():
        for r in rows:
            if r.get("x_in") is not None:
                at.setdefault(round(r["t"], 4), []).append((r["x_in"], r["y_in"]))
    t_seed = win["window"]["t_seed"]
    d = sorted(min(math.hypot(r["x_in"] - x, r["y_in"] - y) for x, y in at[round(r["t"], 4)])
               for rows in win["tracks"].values() for r in rows
               if r["t"] >= t_seed and r.get("x_in") is not None and round(r["t"], 4) in at)
    assert len(d) > 400
    assert d[int(0.95 * (len(d) - 1))] < 6.0


def _swap_partners(prev, a, b):
    p = copy.deepcopy(prev)
    p["tracks"][a], p["tracks"][b] = p["tracks"][b], p["tracks"][a]
    for tm in (a, b):
        for r in p["tracks"][tm]:
            r["team"] = tm
    return p


def test_identity_follows_previous_solve(data, win):
    a, b = data["teams"]["red"]
    swapped = solve_window(data["det"], data["ppl"], data["teams"], data["reg"], None, _swap_partners(data["prev"], a, b), W)
    t_seed = win["window"]["t_seed"]
    pos = lambda res, tm: {round(r["t"], 4): (r["x_in"], r["y_in"]) for r in res["tracks"][tm] if r["t"] >= t_seed and r.get("x_in") is not None}  # noqa: E731
    pa, pb_sw = pos(win, a), pos(swapped, b)
    common = sorted(set(pa) & set(pb_sw))
    assert len(common) > 100
    assert all(math.hypot(pa[t][0] - pb_sw[t][0], pa[t][1] - pb_sw[t][1]) < 1e-6 for t in common)


def test_team_identity_is_sticky(data):
    prev = copy.deepcopy(data["prev"])
    tm = data["teams"]["blue"][0]
    prev["labels"][tm] = (tm, "team")
    r = solve_window(data["det"], data["ppl"], data["teams"], data["reg"], None, prev, W)
    assert r["labels"][tm] == (tm, "team")


def test_no_window_when_match_too_short(data):
    det = [s for s in data["det"] if s["t"] <= 35.0]
    with pytest.raises(NoWindow, match="shorter than the window"):
        solve_window(det, data["ppl"], data["teams"], data["reg"], None, data["prev"], W)


def test_no_window_when_teams_differ(data):
    other = {"red": data["teams"]["blue"], "blue": data["teams"]["red"]}
    with pytest.raises(NoWindow, match="same teams"):
        solve_window(data["det"], data["ppl"], other, data["reg"], None, data["prev"], W)


def test_find_seeds_refuses_when_a_robot_has_no_det_row(data):
    prev = copy.deepcopy(data["prev"]["tracks"])
    tm = next(iter(prev))
    for r in prev[tm]:
        if 20.0 <= r["t"] <= 32.0:
            r["src"] = "bridge"
    clean = [{"t": s["t"], "dets": clean_dets(s["dets"])} for s in data["det"]]
    with pytest.raises(NoWindow):
        find_seeds(clean, prev, 22.0, 32.0)
    si, seeds = find_seeds(clean, data["prev"]["tracks"], 22.0, 32.0)
    assert len(seeds) == 4 and 22.0 <= clean[si]["t"] <= 32.0
