"""I5 live stats: Level 0 (tracks) and Level 1 (alliance TIP timeline) per match, live and final.

Pure functions on data. Uses the frozen `ftc_stats.stats.analytics.analyze_match_tracks` as is and adds the
definitions it lacks (docs/scouting-plan.md in the lab repo: "Measures per angle", "Cheapest plan").

Every output says its source: `status` is "final" or "live_provisional"; each robot row names the track source, the TIP
source and the LEAVE/PARK source. An estimate always carries method, range and k; it is never a plain number.
"""
from __future__ import annotations

import inspect
import math
from dataclasses import dataclass

import numpy as np

from ftc_stats.events.detect_events import robot_kinematics
from ftc_stats.field.project_game import load_game_3d
from ftc_stats.stats.analytics import HIVE_RANGE_IN, analyze_match_tracks, phase_of
from beekeeper import ftcscout_match as fsm

VISIT_MIN_S = 0.8        # first proposal (scouting plan, "Shooting visit")
VISIT_MERGE_GAP_S = 1.0  # stretches less than this apart merge
# Still threshold: the frozen `robot_kinematics` dead-robot speed (speed < 3 in/s), read from its signature, not copied.
STILL_SPEED_IN_S = inspect.signature(robot_kinematics).parameters["dead_speed_in_s"].default
DEAD_ROBOT_S = 10.0      # a robot still for more than this long is dead under the HIVE, not shooting (plan edge case)
RANGE_NOTE = "HIVE_RANGE_IN 60 in is a first proposal, not yet checked (scouting plan step P2)"
ELEMENTS_PER_TIP = (8, 9)   # scouting plan "Game facts": a TIP happens at about 8-9 elements
ELEMENTS_FIRST_TIP = (5, 6)  # 3 NECTAR are pre-staged in the up CELL
TIP_SOURCES = ("overlay", "test_synthetic")


@dataclass(frozen=True)
class TipChange:
    """The overlay counter of `alliance` read `count` at match time `match_t` (s)."""
    alliance: str
    count: int
    match_t: float
    source: str = "overlay"

    def __post_init__(self) -> None:
        if self.source not in TIP_SOURCES:
            raise ValueError(f"unknown TIP source {self.source!r}")


def _active(pts: list[dict]) -> list[dict]:
    return [p for p in sorted(pts, key=lambda p: float(p["t"])) if phase_of(float(p["t"])) != "transition"]


def dead_points(pts: list[dict], *, still_in_s: float = STILL_SPEED_IN_S, dead_s: float = DEAD_ROBOT_S,
                max_step_s: float = 1.0) -> set[int]:
    """Indices of points inside a still run longer than dead_s (centred speed < still_in_s, as `robot_kinematics`).
    A run ends at a gap over max_step_s; its length is last sample time minus first."""
    n, dead, run = len(pts), set(), []

    def flush() -> None:
        if run and float(pts[run[-1]]["t"]) - float(pts[run[0]]["t"]) > dead_s:
            dead.update(run)
        run.clear()

    for k in range(n):
        p0, p1 = pts[max(0, k - 1)], pts[min(n - 1, k + 1)]
        dt = max(float(p1["t"]) - float(p0["t"]), 1e-3)
        still = math.hypot(p1["x_in"] - p0["x_in"], p1["y_in"] - p0["y_in"]) / dt < still_in_s
        if run and float(pts[k]["t"]) - float(pts[run[-1]]["t"]) > max_step_s:
            flush()
        if still:
            run.append(k)
        else:
            flush()
    flush()
    return dead


def hive_visits(pts: list[dict], hx: float, *, range_in: float = HIVE_RANGE_IN, min_s: float = VISIT_MIN_S,
                merge_gap_s: float = VISIT_MERGE_GAP_S, max_step_s: float = 1.0, dead_s: float = DEAD_ROBOT_S) -> list[dict]:
    """Shooting visits: within range_in of the HIVE centre (hx, 0) for >= min_s; gaps < merge_gap_s merge.

    Input: active points (no transition). Phases never merge. Duration = last in-range sample - first.
    Points of a robot still (< STILL_SPEED_IN_S) for more than dead_s are dropped first: a dead robot under the HIVE is
    not a visit (scouting plan edge case). dead_s=None keeps them.
    """
    if dead_s is not None:
        dead = dead_points(pts, dead_s=dead_s, max_step_s=max_step_s)
        pts = [p for k, p in enumerate(pts) if k not in dead]
    stretches: list[list] = []  # [t0, t1, phase, n, n_det]
    prev = None
    for p in pts:
        t = float(p["t"])
        inr = math.hypot(p["x_in"] - hx, p["y_in"]) <= range_in
        if not inr:
            prev = None
            continue
        ph = phase_of(t)
        det = p.get("src", "det") in ("det", "snap")
        if prev is not None and stretches and stretches[-1][2] == ph and t - prev <= max_step_s:
            s = stretches[-1]; s[1] = t; s[3] += 1; s[4] += det
        else:
            stretches.append([t, t, ph, 1, int(det)])
        prev = t
    merged: list[list] = []
    for s in stretches:
        if merged and merged[-1][2] == s[2] and round(s[0] - merged[-1][1], 3) < merge_gap_s:
            m = merged[-1]; m[1] = s[1]; m[3] += s[3]; m[4] += s[4]
        else:
            merged.append(list(s))
    return [{"t0": round(s[0], 2), "t1": round(s[1], 2), "dur_s": round(s[1] - s[0], 2), "phase": s[2],
             "det_frac": round(s[4] / s[3], 2)} for s in merged if round(s[1] - s[0], 3) >= min_s]


def auto_path(pts: list[dict]) -> dict:
    a = [p for p in pts if phase_of(float(p["t"])) == "auto"]
    if len(a) < 2:
        return {"status": "manual", "reason": f"{len(a)} AUTO samples"}
    x0, y0 = a[0]["x_in"], a[0]["y_in"]
    path = sum(math.hypot(b["x_in"] - c["x_in"], b["y_in"] - c["y_in"]) for c, b in zip(a, a[1:]) if 0 < b["t"] - c["t"] <= 1.0)
    return {"start_xy": [x0, y0], "end_xy": [a[-1]["x_in"], a[-1]["y_in"]], "path_in": round(path, 1),
            "displacement_in": round(math.hypot(a[-1]["x_in"] - x0, a[-1]["y_in"] - y0), 1),
            "max_from_start_in": round(max(math.hypot(p["x_in"] - x0, p["y_in"] - y0) for p in a), 1)}


def _step(pts: list[dict]) -> float:
    ts = [float(p["t"]) for p in pts]
    return float(np.median(np.diff(ts))) if len(ts) > 1 else 0.1


def level0(tracks: dict[str, list[dict]], alliance_left: str = "red", *, game: dict | None = None,
           speed_floor_in_s: float | None = None) -> dict[str, dict]:
    """Per robot Level 0 from tracks. LEAVE/PARK here are from tracks; `merge_ftcscout` applies FTCScout."""
    g = game if game is not None else load_game_3d()
    an = analyze_match_tracks(tracks, alliance_left=alliance_left, game=g)
    sign = 1.0 if alliance_left == "red" else -1.0
    out: dict[str, dict] = {}
    for tm, a in an["per_robot"].items():
        if not a.get("n_samples"):
            out[tm] = {"status": "manual", "reason": "no samples"}
            continue
        pts = _active(tracks[tm])
        dt = _step(pts)
        hx = sign * float(g["hive"][f"{a['alliance']}_center_x_in"])
        v95 = a["speed_p95_in_s"]
        st = "floor_not_measured" if speed_floor_in_s is None else ("above_floor" if v95 > speed_floor_in_s else "below_floor")
        visits = hive_visits(pts, hx)
        lp = {k: a[k] for k in ("leave", "auto_park", "teleop_park")}
        out[tm] = {
            "alliance": a["alliance"],
            "max_speed": {"p95_in_s": v95, "noise_floor_in_s": speed_floor_in_s, "status": st,
                          "note": "p95 of centred finite-difference speed; report only above the still-robot p95 (plan, Max speed)"},
            "distance_in": a["path_length_in"],
            "still_time_s": a["dead_time_s"],  # frozen definition: speed < 3 in/s for >= 2 s, outside the loading zone
            "zone_time_s": {"own_half": round(a["own_half_pct"] / 100 * a["n_samples"] * dt, 1),
                            "loading_zone": round(a["loading_zone_pct"] / 100 * a["n_samples"] * dt, 1),
                            "hive_range": round(a["hive_range_pct"] / 100 * a["n_samples"] * dt, 1)},
            "hive_visits": {"n": len(visits), "total_s": round(sum(v["dur_s"] for v in visits), 1), "visits": visits,
                            "min_s": VISIT_MIN_S, "merge_gap_s": VISIT_MERGE_GAP_S, "range_in": HIVE_RANGE_IN, "note": RANGE_NOTE},
            "auto_path": auto_path(pts),
            "leave_park": {**lp, "source": "tracks", **{k: a.get(k) for k in a if k.endswith(("_status", "_reason"))}},
            "contacts": {k: a[k] for k in ("collisions_n", "opp_contact_s", "partner_contact_s", "defended_s", "pin_episodes_n")},
            "coverage": {"active_coverage_pct": a["active_coverage_pct"], "det_pct": a["det_pct"]},
        }
    return out


def merge_ftcscout(l0: dict[str, dict], truth: dict[str, dict]) -> list[dict]:
    """FTCScout wins LEAVE/PARK; sets l0[team]['leave_park'] to the winning values, returns the comparison rows."""
    rows = fsm.compare_leave_park({t: r.get("leave_park", {}) for t, r in l0.items()}, truth)
    for r in rows:
        if r["team"] in l0 and "leave_park" in l0[r["team"]]:
            lp = l0[r["team"]]["leave_park"]
            lp[r["measure"]] = r["value"]
            lp.setdefault("verdict", {})[r["measure"]] = r["verdict"]
            lp["source"] = "FTCScout" if r["value_source"] == "FTCScout" else lp["source"]
    return rows


def tip_events(timeline: list[TipChange], alliance: str) -> tuple[list[dict], list[str]]:
    """Counter rises of one alliance -> [{t, n, first, source}]. A drop or repeat is ignored and flagged."""
    ev, flags, prev = [], [], 0
    for c in sorted((c for c in timeline if c.alliance == alliance), key=lambda c: c.match_t):
        if c.count > prev:
            ev.append({"t": c.match_t, "n": c.count - prev, "first": prev == 0, "source": c.source})
            prev = c.count
        elif c.count < prev:
            flags.append(f"{alliance} counter fell {prev}->{c.count} at {c.match_t:.1f} s (ignored)")
    return ev, flags


def _est(lo: float, hi: float, k: int) -> dict:
    return {"per_visit_lo": round(lo / k, 2), "per_visit_hi": round(hi / k, 2), "k_visits": k,
            "method": "tip_bounded_fill", "elements_per_tip": [lo, hi], "status": "estimate"}


def level1(l0: dict[str, dict], timeline: list[TipChange], now_t: float | None = None) -> dict:
    """Per alliance: TIP times, intervals, fill for solo intervals (estimate), alliance-only value for shared ones."""
    alliances, per_robot, flags = {}, {}, []
    for al in ("red", "blue"):
        team_v = {tm: r["hive_visits"]["visits"] for tm, r in l0.items() if r.get("alliance") == al and "hive_visits" in r}
        ev, fl = tip_events(timeline, al)
        flags += fl
        ivs, t_prev = [], 0.0
        for e in ev:
            lo, hi = ELEMENTS_FIRST_TIP if e["first"] else ELEMENTS_PER_TIP
            vis = {tm: [v for v in vs if t_prev <= v["t0"] < e["t"]] for tm, vs in team_v.items()}
            vis = {tm: v for tm, v in vis.items() if v}
            iv = {"t0": round(t_prev, 2), "t1": e["t"], "n_tips": e["n"], "first": e["first"], "source": e["source"],
                  "robots": {tm: len(v) for tm, v in vis.items()}}
            if e["n"] > 1:
                iv.update(kind="unresolved", reason=f"counter rose by {e['n']} between two reads; interval not split")
            elif len(vis) == 0:
                iv.update(kind="no_visit", reason="TIP with no robot visit in range (track gap or range too small)")
            elif len(vis) == 1:
                (tm, v), = vis.items()
                iv.update(kind="solo", robot=tm, **_est(lo, hi, len(v)))
            else:
                iv.update(kind="shared", alliance_elements=[lo, hi], split=None,
                          note="alliance value only, never split between robots")
            ivs.append(iv)
            t_prev = e["t"]
        open_iv = None
        if now_t is not None and now_t > t_prev:
            open_iv = {"t0": round(t_prev, 2), "t1": None, "visits": {tm: len([v for v in vs if v["t0"] >= t_prev]) for tm, vs in team_v.items()}}
        alliances[al] = {"tip_times": [e["t"] for e in ev], "tip_counts": [e["n"] for e in ev], "intervals": ivs,
                         "open_interval": open_iv, "tip_source": sorted({e["source"] for e in ev}) or ["none"]}
    for tm, r in l0.items():
        if "alliance" not in r:
            continue
        solo = [iv for iv in alliances[r["alliance"]]["intervals"] if iv["kind"] == "solo" and iv["robot"] == tm]
        shared = [iv for iv in alliances[r["alliance"]]["intervals"] if iv["kind"] == "shared" and tm in iv["robots"]]
        k = sum(iv["k_visits"] for iv in solo)
        lo = sum(iv["elements_per_tip"][0] for iv in solo)
        hi = sum(iv["elements_per_tip"][1] for iv in solo)
        fill = None
        if solo:
            fill = {"per_visit_lo": round(lo / k, 2), "per_visit_hi": round(hi / k, 2), "k_visits": k, "n_intervals": len(solo),
                    "method": "tip_bounded_fill", "status": "estimate"}
        per_robot[tm] = {"delivered_per_visit": fill, "n_solo_intervals": len(solo), "n_shared_intervals": len(shared),
                         "reason_none": None if solo else "no TIP interval with only this robot visiting"}
    return {"alliances": alliances, "per_robot": per_robot, "flags": flags}


def _cut(tracks: dict[str, list[dict]], now_t: float | None) -> dict[str, list[dict]]:
    return tracks if now_t is None else {tm: [p for p in pts if float(p["t"]) <= now_t] for tm, pts in tracks.items()}


def match_stats(doc: dict, timeline: list[TipChange], *, match_id: str, ftcscout_match: dict | None = None,
                meta: dict | None = None, now_t: float | None = None, game: dict | None = None,
                speed_floor_in_s: float | None = None) -> dict:
    """Stats of one match. status 'final' only when the tracks are not provisional and now_t is None."""
    prov = bool(doc.get("provisional")) or now_t is not None
    tracks = _cut(doc["tracks"], now_t)
    l0 = level0(tracks, doc.get("alliance_left", "red"), game=game, speed_floor_in_s=speed_floor_in_s)
    rows: list[dict] = []
    if ftcscout_match is not None:
        truth = fsm.per_station(ftcscout_match)
        if truth:
            rows = merge_ftcscout(l0, truth)
    l1 = level1(l0, timeline, now_t)
    status = "live_provisional" if prov else "final"
    tsrc = sorted({s for al in l1["alliances"].values() for s in al["tip_source"]})
    src = {"tracks": "provisional" if prov else "final", "tip": "+".join(tsrc),
           "leave_park": "FTCScout" if rows else "tracks", "ftcscout_published": bool(rows)}
    label = f"{status}; tracks {src['tracks']}; TIP {src['tip']}; LEAVE/PARK {src['leave_park']}"
    for tm, r in l0.items():
        r["source"] = label
        r["level1"] = l1["per_robot"].get(tm)
    flags = list(l1["flags"])
    flags += [f"manual: {tm} {r.get('reason')}" for tm, r in l0.items() if r.get("status") == "manual"]
    flags += [f"manual: {tm} {k} {v}" for tm, r in l0.items() for k, v in r.get("leave_park", {}).items() if k.endswith("_reason")]
    if prov:
        flags.append("provisional")
    if "test_synthetic" in tsrc:
        flags.append("TIP times are test_synthetic, not read from the overlay")
    if any(iv["kind"] == "solo" for al in l1["alliances"].values() for iv in al["intervals"]):
        flags.append("estimate")
    all_ts = [float(p["t"]) for pts in tracks.values() for p in pts]
    m = dict(meta or {})
    m.setdefault("track_hz", round(1 / _step(next(iter(tracks.values()))), 1) if tracks and next(iter(tracks.values())) else None)
    return {"match_id": match_id, "status": status, "as_of_t": now_t if now_t is not None else (max(all_ts) if all_ts else None),
            "alliance_left": doc.get("alliance_left", "red"), "teams": doc.get("teams"), "source": src, "meta": m,
            "robots": l0, "level1": l1["alliances"], "leave_park_compare": rows,
            "ftcscout_tips": fsm.tip_counts(ftcscout_match) if ftcscout_match else None, "flags": flags}


def live_update(provisional_doc: dict, timeline: list[TipChange], now_t: float, *, match_id: str, **kw) -> dict:
    """Call every 2 s with the provisional tracks and the TIP timeline so far. Never returns status 'final'."""
    d = dict(provisional_doc, provisional=True)
    return match_stats(d, timeline, match_id=match_id, now_t=now_t, **kw)
