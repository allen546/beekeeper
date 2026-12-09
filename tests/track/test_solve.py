"""Unit tests for Stage 3c MILP tracker (crossing recovery, audit C1/C5/B4, solo lab mode)."""
from __future__ import annotations

import importlib.util
import pytest

from ftc_stats.track.solve import (
    bridge_and_assemble,
    build_edges,
    build_tracklets,
    clean_dets,
    infer_alliance_left,
    seed_starts,
    solve_milp_paths,
)

HAS_SCIPY = importlib.util.find_spec("scipy") is not None


def _det(fx: float, fy: float, conf: float = 0.9, tag: str = "ok") -> dict:
    # Simple synthetic 720p box mapping from floor inches so boxes don't overlap when robots are apart.
    cx, cy = 640.0 + fx * 4.0, 420.0 - fy * 2.5
    return {"fx": fx, "fy": fy, "box": [cx - 30, cy - 40, cx + 30, cy + 40], "conf": conf, "tag": tag}


def test_infer_alliance_left_handles_flipped_venue_audit_c1() -> None:
    teams = {"red": ["1001", "1002"], "blue": ["2001", "2002"]}
    # Left seeds (0, 1) read Blue teams; right seeds (2, 3) read Red teams -> Blue on left (e.g. USRINKS).
    anchors = {
        0: {"team_ll": {"2001": 8.0, "2002": -6.0, "1001": -10.0, "1002": -10.0}},
        2: {"team_ll": {"1001": 7.0, "1002": -5.0, "2001": -10.0, "2002": -10.0}},
    }
    assert infer_alliance_left([0, 1, 2, 3], teams, anchors) == "blue"
    assert infer_alliance_left([0, 1, 2, 3], teams, {}) == "red"


def test_build_edges_backward_fallback_audit_c5() -> None:
    """Audit C5 regression: a long tracklet starting early but ending late must not be skipped."""
    t0 = {"id": 0, "start_t": 0.0, "end_t": 40.0, "start_pos": (0, 0), "end_pos": (0, 0), "start_vel": (0, 0), "end_vel": (0, 0), "obs": []}
    t1 = {"id": 1, "start_t": 1.0, "end_t": 2.0, "start_pos": (50, 50), "end_pos": (50, 50), "start_vel": (0, 0), "end_vel": (0, 0), "obs": []}
    # t2 starts at t=55 -> t1 is 53 s away (> FALLBACK_EDGE_DT_S=35), t0 is only 15 s away!
    # Old code broke out of the backward loop on t1 and missed the valid edge (0 -> 2).
    t2 = {"id": 2, "start_t": 55.0, "end_t": 56.0, "start_pos": (5, 5), "end_pos": (5, 5), "start_vel": (0, 0), "end_vel": (0, 0), "obs": []}
    edges = build_edges([t0, t1, t2])
    assert any(u == 0 and v == 2 for u, v, _, _ in edges)


def test_bridge_caps_at_max_hold_s_audit_b4() -> None:
    tr0 = {"id": 0, "obs": [{"t": 0.0, "fx": 0.0, "fy": 0.0, "box": [0, 0, 10, 10], "conf": 0.9}]}
    tr1 = {"id": 1, "obs": [{"t": 15.0, "fx": 10.0, "fy": 0.0, "box": [10, 0, 20, 10], "conf": 0.9}]}
    times = [float(k) for k in range(16)]
    out = bridge_and_assemble([tr0, tr1], {"1001": [0, 1]}, times, {"red": ["1001"], "blue": []}, max_hold_s=8.0)
    # Gap of 15 s > 8 s must NOT be bridged.
    assert [r["t"] for r in out["1001"]] == [0.0, 15.0]


@pytest.mark.skipif(not HAS_SCIPY, reason="scipy not installed in this venv")
def test_milp_recovers_crossing_identities_and_supports_solo_practice() -> None:
    # 4 robots start separated; Red 1001 and 1002 cross near t=1.0s (dropped into mix),
    # then separate and signs anchor them cleanly after the mix.
    samples = []
    for k in range(25):
        t = k * 0.1
        if 0.8 <= t <= 1.2:
            # Close pass of R1 & R2 (within ISO_DIST_IN -> breaks tracklets)
            dets = [_det(-20.0, 0.0), _det(-18.0, 2.0), _det(40.0, -30.0), _det(40.0, 30.0)]
        elif t < 0.8:
            dets = [_det(-40.0, -30.0 + 30 * t), _det(-40.0, 30.0 - 30 * t), _det(40.0, -30.0), _det(40.0, 30.0)]
        else:
            # After crossing, trajectories continue cleanly on swapped Y sides
            dets = [_det(-40.0, 10.0 + 15 * (t - 1.2)), _det(-40.0, -10.0 - 15 * (t - 1.2)), _det(40.0, -30.0), _det(40.0, 30.0)]
        samples.append({"t": t, "dets": clean_dets(dets)})

    teams = {"red": ["1001", "1002"], "blue": ["2001", "2002"]}
    seed_t, seed_dets = seed_starts(samples, 4, t_start=0.0)
    trks, seed_ids = build_tracklets(samples, seed_t, seed_dets)
    edges = build_edges(trks)

    # Anchor post-mix tracklets by sign evidence: upper post-mix = 1001, lower post-mix = 1002
    anchors = {}
    for tr in trks:
        if tr["start_t"] > 1.2 and tr["start_pos"][0] < 0:
            if tr["start_pos"][1] > 0:
                anchors[tr["id"]] = {"team_ll": {"1001": 10.0, "1002": -10.0, "2001": -10.0, "2002": -10.0}}
            else:
                anchors[tr["id"]] = {"team_ll": {"1002": 10.0, "1001": -10.0, "2001": -10.0, "2002": -10.0}}

    paths, side = solve_milp_paths(trks, edges, seed_ids, teams, anchors=anchors)
    assert side == "red"
    assert set(paths) == {"1001", "1002", "2001", "2002"}
    # Post-mix upper tracklet must be assigned to 1001, lower to 1002
    assert trks[paths["1001"][-1]]["end_pos"][1] > 0
    assert trks[paths["1002"][-1]]["end_pos"][1] < 0

    # Solo 1-robot practice drill (N=1)
    solo_samples = [{"t": k * 0.1, "dets": [_det(-30.0 + k, 10.0)]} for k in range(10)]
    st, sd = seed_starts(solo_samples, 1, t_start=0.0)
    strks, sids = build_tracklets(solo_samples, st, sd)
    spaths, _ = solve_milp_paths(strks, build_edges(strks), sids, {"red": ["19641"], "blue": []})
    assert list(spaths.keys()) == ["19641"] and len(spaths["19641"]) == 1


def test_parked_and_contact_chaining_preserves_close_robots_and_snaps_gaps() -> None:
    """Two stationary robots 20 in apart (< ISO_DIST_IN) must stay chained (not break into 1-frame shards)."""
    samples = []
    for k in range(12):
        t = round(k * 0.08, 4)
        # Stationary side-by-side at x=-10 and x=+10 (dist=20 in < 24 in, boxes non-overlapping)
        d1 = {"fx": -10.0, "fy": 50.0, "box": [560.0, 380.0, 610.0, 440.0], "conf": 0.9, "tag": "ok"}
        d2 = {"fx": 10.0, "fy": 50.0, "box": [640.0, 380.0, 690.0, 440.0], "conf": 0.9, "tag": "ok"}
        samples.append({"t": t, "dets": [d1, d2]})
    st, sd = seed_starts(samples, 2, t_start=0.0)
    trks, sids = build_tracklets(samples, st, sd)
    assert len(trks) == 2
    assert all(len(trks[i]["obs"]) == 12 for i in sids)

    # Test unclaimed ok detection snapping inside a bridged gap
    tr0 = {"id": 0, "obs": [{"t": 0.0, "fx": 0.0, "fy": 0.0, "box": [100, 100, 140, 140], "conf": 0.9}]}
    tr1 = {"id": 1, "obs": [{"t": 1.0, "fx": 20.0, "fy": 0.0, "box": [180, 100, 220, 140], "conf": 0.9}]}
    mid_det = {"fx": 11.0, "fy": 1.0, "box": [144, 102, 184, 142], "conf": 0.85, "tag": "ok"}
    snap_samples = [{"t": 0.0, "dets": []}, {"t": 0.5, "dets": [mid_det]}, {"t": 1.0, "dets": []}]
    out = bridge_and_assemble([tr0, tr1], {"1001": [0, 1]}, [0.0, 0.5, 1.0], {"red": ["1001"], "blue": []}, samples=snap_samples)
    mid = next(p for p in out["1001"] if p["t"] == 0.5)
    assert mid["src"] == "snap" and mid["x_in"] == 11.0

