"""First-round 2D trajectory analytics from Stage 3 floor tracks (zero video decoding).

Computes per-robot mobility, spatial occupancy, and pairwise robot-robot interactions
(collisions, close contact / defense, and pinning) directly from 2D field coordinates `(x_in, y_in)`.
Active play excludes the mandatory 8-second AUTO->TELEOP transition (30.0..38.0 s).
"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np

from ftc_stats.events.detect_events import (
    AUTO_END_S,
    MATCH_END_S,
    TELEOP_START_S,
    detect_leave_and_park,
    robot_kinematics,
)
from ftc_stats.field.project_game import in_loading_zone, load_game_3d

CONTACT_DIST_IN = 22.0        # two 18x18 in robots touch at 18 in face-to-face (~25.5 in corner-to-corner)
COLLISION_DIST_IN = 19.5      # hard body-to-body impact requires closer than glancing corner clearance
MIN_CONTACT_S = 0.24          # >= 3 samples at 12.5 fps; filters 1-frame detector jitter
MERGE_GAP_S = 0.40            # merge brief separation/jitter inside one contact episode
COLLISION_CLOSING_IN_S = 30.0 # smoothed (~0.24s) approach speed (-dd/dt) indicating an impact
COLLISION_DV_IN_S = 28.0      # velocity-vector change |dv| across closest approach
COLLISION_MIN_DET_FRAC = 0.75 # never call an interpolated bridge gap a collision
PIN_MIN_S = 2.0               # sustained opponent stall (>= 5.0 s also flagged for FTC R702)
PIN_SLOW_IN_S = 10.0
HIVE_RANGE_IN = 60.0          # practical launch-zone radius around own HIVE center
ACTIVE_PLAY_S = AUTO_END_S + (MATCH_END_S - TELEOP_START_S)  # 30 + 120 = 150 s


def phase_of(t: float) -> str:
    if 0.0 <= t <= AUTO_END_S:
        return "auto"
    if TELEOP_START_S <= t <= MATCH_END_S:
        return "teleop"
    return "transition"


def _velocities(pts: list[dict]) -> dict[float, tuple[float, float, float]]:
    """Centered finite-difference (vx, vy, speed) in in/s keyed by rounded timestamp."""
    out: dict[float, tuple[float, float, float]] = {}
    n = len(pts)
    if n == 0:
        return out
    if n == 1:
        out[round(float(pts[0]["t"]), 4)] = (0.0, 0.0, 0.0)
        return out
    for k, p in enumerate(pts):
        p0, p1 = pts[max(0, k - 1)], pts[min(n - 1, k + 1)]
        dt = float(p1["t"]) - float(p0["t"])
        if dt <= 1e-3 or dt > 1.0:
            vx, vy = 0.0, 0.0
        else:
            vx = (float(p1["x_in"]) - float(p0["x_in"])) / dt
            vy = (float(p1["y_in"]) - float(p0["y_in"])) / dt
        out[round(float(p["t"]), 4)] = (vx, vy, math.hypot(vx, vy))
    return out


def _accelerations(pts: list[dict], vels: dict[float, tuple[float, float, float]]) -> list[float]:
    acc: list[float] = []
    for a, b in zip(pts, pts[1:]):
        dt = float(b["t"]) - float(a["t"])
        if dt <= 1e-3 or dt > 0.5:
            continue
        ta, tb = round(float(a["t"]), 4), round(float(b["t"]), 4)
        vxa, vya, _ = vels[ta]
        vxb, vyb, _ = vels[tb]
        acc.append(math.hypot(vxb - vxa, vyb - vya) / dt)
    return acc


def detect_contacts(
    tracks: dict[str, list[dict]],
    *,
    contact_dist_in: float = CONTACT_DIST_IN,
    min_duration_s: float = MIN_CONTACT_S,
    merge_gap_s: float = MERGE_GAP_S,
    collision_closing_in_s: float = COLLISION_CLOSING_IN_S,
    collision_dv_in_s: float = COLLISION_DV_IN_S,
    pin_min_s: float = PIN_MIN_S,
) -> list[dict]:
    """Detect pairwise robot-robot contact episodes, collisions (impacts), and pins during active play."""
    sorted_tracks = {tm: sorted(pts, key=lambda p: float(p["t"])) for tm, pts in tracks.items() if pts}
    by_t = {tm: {round(float(p["t"]), 4): p for p in pts} for tm, pts in sorted_tracks.items()}
    vels = {tm: _velocities(pts) for tm, pts in sorted_tracks.items()}
    alliance_of = {tm: pts[0]["alliance"] for tm, pts in sorted_tracks.items()}

    episodes: list[dict] = []
    for tm_a, tm_b in combinations(sorted(sorted_tracks), 2):
        shared_ts = sorted(t for t in (set(by_t[tm_a]) & set(by_t[tm_b])) if phase_of(t) != "transition")
        if len(shared_ts) < 2:
            continue

        dists = [
            math.hypot(by_t[tm_a][t]["x_in"] - by_t[tm_b][t]["x_in"], by_t[tm_a][t]["y_in"] - by_t[tm_b][t]["y_in"])
            for t in shared_ts
        ]

        # Extract raw contiguous contact runs (never merge across AUTO/TELEOP boundary).
        runs: list[list[int]] = []
        cur: list[int] = []
        for idx, (t, d) in enumerate(zip(shared_ts, dists)):
            if d <= contact_dist_in:
                if cur and (phase_of(t) != phase_of(shared_ts[cur[-1]]) or t - shared_ts[cur[-1]] > merge_gap_s):
                    runs.append(cur)
                    cur = []
                cur.append(idx)
            elif cur and (t - shared_ts[cur[-1]] > merge_gap_s or phase_of(t) != phase_of(shared_ts[cur[-1]])):
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)

        kind = "partner" if alliance_of[tm_a] == alliance_of[tm_b] else "opponent"

        for run in runs:
            i0, i1 = run[0], run[-1]
            t0, t1 = shared_ts[i0], shared_ts[i1]
            # Include one sample step so a 3-sample run at 12.5 fps spans ~0.24 s cleanly.
            dt_step = float(np.median(np.diff(shared_ts[max(0, i0 - 1) : min(len(shared_ts), i1 + 2)]))) if len(shared_ts) > 1 else 0.08
            dur = (t1 - t0) + min(dt_step, 0.12)
            if dur < min_duration_s:
                continue

            min_idx = min(run, key=lambda idx: dists[idx])
            t_min = shared_ts[min_idx]
            pa, pb = by_t[tm_a][t_min], by_t[tm_b][t_min]

            # Ignore starting-lineup proximity at t=0 (robots start legally parked side-by-side and separate).
            if t0 <= 0.5:
                sa0, sb0 = sorted_tracks[tm_a][0], sorted_tracks[tm_b][0]
                start_d = math.hypot(sa0["x_in"] - sb0["x_in"], sa0["y_in"] - sb0["y_in"])
                if start_d <= contact_dist_in + 2.0 and dists[min_idx] >= start_d - 3.0:
                    continue

            mid_xy = [round(float(0.5 * (pa["x_in"] + pb["x_in"])), 1), round(float(0.5 * (pa["y_in"] + pb["y_in"])), 1)]

            # Peak closing speed (-dd/dt) over ~0.24 s windows in [t0 - 0.5 s, t_min] (filters 1-frame bbox jitter).
            max_closing = 0.0
            for k in range(max(1, i0 - 6), min_idx + 1):
                for j in range(max(0, k - 4), k):
                    dt = shared_ts[k] - shared_ts[j]
                    if 0.18 <= dt <= 0.45 and phase_of(shared_ts[k]) == phase_of(shared_ts[j]):
                        closing = (dists[j] - dists[k]) / dt
                        if closing > max_closing:
                            max_closing = closing
                        break

            # Peak velocity-vector impulse |v_after - v_before| within +-0.40 s of closest approach.
            max_dv = 0.0
            for tm in (tm_a, tm_b):
                before_ts = [t for t in shared_ts[max(0, min_idx - 5) : min_idx + 1] if t_min - 0.40 <= t <= t_min - 0.05]
                after_ts = [t for t in shared_ts[min_idx : min(len(shared_ts), min_idx + 6)] if t_min + 0.05 <= t <= t_min + 0.40]
                if before_ts and after_ts:
                    vbx = float(np.mean([vels[tm][t][0] for t in before_ts]))
                    vby = float(np.mean([vels[tm][t][1] for t in before_ts]))
                    vax = float(np.mean([vels[tm][t][0] for t in after_ts]))
                    vay = float(np.mean([vels[tm][t][1] for t in after_ts]))
                    max_dv = max(max_dv, math.hypot(vax - vbx, vay - vby))

            # Provenance: how much of the contact came from real detections vs bridged interpolation?
            both_det = sum(
                1 for k in run
                if by_t[tm_a][shared_ts[k]].get("src", "det") in ("det", "snap")
                and by_t[tm_b][shared_ts[k]].get("src", "det") in ("det", "snap")
            )
            det_frac = round(both_det / max(len(run), 1), 2)

            # Guard against fake collisions manufactured by sustained partial-occlusion box shrinkage during approach.
            occ_approach = False
            app_slice = list(range(max(0, i0 - 4), min_idx + 1))
            for tm in (tm_a, tm_b):
                n_occ = sum(1 for k in app_slice if by_t[tm][shared_ts[k]].get("occ_edges"))
                if app_slice and (n_occ / len(app_slice)) >= 0.50:
                    occ_approach = True
                    break
                # Fallback single-edge shrinkage check when tracks were not run through stabilize_tracks_projection.
                if n_occ == 0:
                    pre_ts = [t for t in shared_ts[max(0, i0 - 15) : max(1, i0 - 2)] if t0 - 1.5 <= t <= t0 - 0.25]
                    if pre_ts:
                        pre_hs = [by_t[tm][t]["box"][3] - by_t[tm][t]["box"][1] for t in pre_ts if by_t[tm][t].get("box")]
                        pre_ws = [by_t[tm][t]["box"][2] - by_t[tm][t]["box"][0] for t in pre_ts if by_t[tm][t].get("box")]
                        cur_b = by_t[tm][t_min].get("box")
                        if pre_hs and cur_b and float(np.median(pre_hs)) > 25.0:
                            mh, mw = float(np.median(pre_hs)), float(np.median(pre_ws))
                            ch, cw = cur_b[3] - cur_b[1], cur_b[2] - cur_b[0]
                            if (ch < 0.72 * mh and abs(cur_b[1] - float(np.median([by_t[tm][t]["box"][1] for t in pre_ts]))) < 8.0) or (
                                cw < 0.72 * mw and (
                                    abs(cur_b[0] - float(np.median([by_t[tm][t]["box"][0] for t in pre_ts]))) < 8.0
                                    or abs(cur_b[2] - float(np.median([by_t[tm][t]["box"][2] for t in pre_ts]))) < 8.0
                                )
                            ):
                                occ_approach = True
                                break

            is_collision = bool(
                dists[min_idx] <= COLLISION_DIST_IN
                and det_frac >= COLLISION_MIN_DET_FRAC
                and not occ_approach
                and max_closing >= collision_closing_in_s
                and max_dv >= collision_dv_in_s
            )

            spd_a = float(np.median([vels[tm_a][shared_ts[k]][2] for k in run]))
            spd_b = float(np.median([vels[tm_b][shared_ts[k]][2] for k in run]))
            is_pin = bool(kind == "opponent" and dur >= pin_min_s and max(spd_a, spd_b) < PIN_SLOW_IN_S)

            episodes.append({
                "teams": [tm_a, tm_b],
                "alliances": [alliance_of[tm_a], alliance_of[tm_b]],
                "kind": kind,
                "phase": phase_of(t_min),
                "t_start": round(t0, 2),
                "t_end": round(t1, 2),
                "t_min": round(t_min, 2),
                "duration_s": round(dur, 2),
                "min_dist_in": round(float(dists[min_idx]), 1),
                "xy_in": mid_xy,
                "max_closing_in_s": round(max_closing, 1),
                "max_dv_in_s": round(max_dv, 1),
                "is_collision": is_collision,
                "occ_suppressed": occ_approach,
                "is_pin": is_pin,
                "pin_5s": bool(is_pin and dur >= 5.0),
                "det_frac": det_frac,
            })

    episodes.sort(key=lambda e: (e["t_start"], e["min_dist_in"]))
    return episodes


def _phase_metrics(
    pts: list[dict],
    alliance: str,
    alliance_left: str,
    game: dict,
    hx: float,
) -> dict:
    if not pts:
        return {"n_samples": 0}
    vels = _velocities(pts)
    speeds = [vels[round(float(p["t"]), 4)][2] for p in pts]
    accels = _accelerations(pts, vels)
    path_len = sum(
        math.hypot(b["x_in"] - a["x_in"], b["y_in"] - a["y_in"])
        for a, b in zip(pts, pts[1:])
        if 0.0 < float(b["t"]) - float(a["t"]) <= 1.0
    )
    own_sign = -1.0 if alliance == alliance_left else 1.0
    n = len(pts)
    own_half = sum(1 for p in pts if p["x_in"] * own_sign >= 0.0)
    in_load = sum(1 for p in pts if in_loading_zone(p["x_in"], p["y_in"], alliance, alliance_left=alliance_left, game=game))
    hive_dists = [math.hypot(p["x_in"] - hx, p["y_in"]) for p in pts]
    in_hive_range = sum(1 for d in hive_dists if d <= HIVE_RANGE_IN)
    return {
        "n_samples": n,
        "path_length_in": round(path_len, 1),
        "speed_mean_in_s": round(float(np.mean(speeds)), 1),
        "speed_p95_in_s": round(float(np.percentile(speeds, 95)), 1),
        "accel_p95_in_s2": round(float(np.percentile(accels, 95)), 1) if accels else 0.0,
        "own_half_pct": round(100.0 * own_half / n, 1),
        "opp_half_pct": round(100.0 * (n - own_half) / n, 1),
        "loading_zone_pct": round(100.0 * in_load / n, 1),
        "hive_range_pct": round(100.0 * in_hive_range / n, 1),
        "mean_hive_dist_in": round(float(np.mean(hive_dists)), 1),
    }


def analyze_match_tracks(
    tracks: dict[str, list[dict]],
    *,
    alliance_left: str = "red",
    game: dict | None = None,
) -> dict:
    """Compute complete first-round 2D trajectory analytics for one match."""
    g = game if game is not None else load_game_3d()
    sign = 1.0 if alliance_left == "red" else -1.0
    lp = detect_leave_and_park(tracks, alliance_left=alliance_left, game=g)
    contacts = detect_contacts(tracks)

    # Estimate sampling step across all tracks for coverage calculation.
    all_ts = sorted({round(float(p["t"]), 4) for pts in tracks.values() for p in pts if phase_of(float(p["t"])) != "transition"})
    dt_est = float(np.median(np.diff(all_ts))) if len(all_ts) > 1 else 0.08
    expected_active = max(1, int(round(ACTIVE_PLAY_S / max(dt_est, 0.01))))

    per_robot: dict[str, dict] = {}
    for tm, pts in sorted(tracks.items()):
        if not pts:
            per_robot[tm] = {"n_samples": 0}
            continue
        pts_s = sorted(pts, key=lambda p: float(p["t"]))
        al = pts_s[0]["alliance"]
        hx = sign * float(g["hive"][f"{al}_center_x_in"])
        own_sign = -1.0 if al == alliance_left else 1.0

        active_pts = [p for p in pts_s if phase_of(float(p["t"])) != "transition"]
        auto_pts = [p for p in active_pts if phase_of(float(p["t"])) == "auto"]
        teleop_pts = [p for p in active_pts if phase_of(float(p["t"])) == "teleop"]

        kin = robot_kinematics(pts_s, alliance=al, alliance_left=alliance_left, game=g)["summary"]
        overall = _phase_metrics(active_pts, al, alliance_left, g, hx)

        # Interaction rollup for this robot
        my_eps = [e for e in contacts if tm in e["teams"]]
        opp_eps = [e for e in my_eps if e["kind"] == "opponent"]
        part_eps = [e for e in my_eps if e["kind"] == "partner"]
        defended_s = sum(e["duration_s"] for e in opp_eps if e["xy_in"][0] * own_sign >= 0.0)

        n_det = sum(1 for p in active_pts if p.get("src", "det") in ("det", "snap"))
        per_robot[tm] = {
            "alliance": al,
            **overall,
            "dead_time_s": kin.get("dead_time_s", 0.0),
            "gimbal_dps_p95": kin.get("gimbal_dps_p95", 0.0),
            "gimbal_dps_max": kin.get("gimbal_dps_max", 0.0),
            "collisions_n": sum(1 for e in my_eps if e["is_collision"]),
            "opp_collisions_n": sum(1 for e in opp_eps if e["is_collision"]),
            "opp_contact_s": round(sum(e["duration_s"] for e in opp_eps), 2),
            "opp_contact_episodes": len(opp_eps),
            "partner_contact_s": round(sum(e["duration_s"] for e in part_eps), 2),
            "pin_episodes_n": sum(1 for e in opp_eps if e["is_pin"]),
            "defended_s": round(defended_s, 2),
            "leave": lp.get(tm, {}).get("leave", False),
            "auto_park": lp.get(tm, {}).get("auto_park", False),
            "teleop_park": lp.get(tm, {}).get("teleop_park", False),
            "active_coverage_pct": round(min(100.0, 100.0 * len(active_pts) / expected_active), 1),
            "det_pct": round(100.0 * n_det / max(len(active_pts), 1), 1),
            "auto": _phase_metrics(auto_pts, al, alliance_left, g, hx),
            "teleop": _phase_metrics(teleop_pts, al, alliance_left, g, hx),
        }

    return {
        "alliance_left": alliance_left,
        "match_summary": {
            "total_contact_episodes": len(contacts),
            "collisions_n": sum(1 for e in contacts if e["is_collision"]),
            "opp_collisions_n": sum(1 for e in contacts if e["kind"] == "opponent" and e["is_collision"]),
            "partner_collisions_n": sum(1 for e in contacts if e["kind"] == "partner" and e["is_collision"]),
            "opp_contact_s": round(sum(e["duration_s"] for e in contacts if e["kind"] == "opponent"), 2),
            "partner_contact_s": round(sum(e["duration_s"] for e in contacts if e["kind"] == "partner"), 2),
            "pin_episodes_n": sum(1 for e in contacts if e["is_pin"]),
        },
        "per_robot": per_robot,
        "contacts": contacts,
    }
