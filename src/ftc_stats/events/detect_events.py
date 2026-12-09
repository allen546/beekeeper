"""Stage 4A: LEAVE/PARK from field trajectories, 3D-projected HIVE TIP detection, and gimbal kinematics.

All field geometry comes from data/field/game_3d.json + Stage 2's calibrated 3D camera so there are
zero per-venue hardcoded pixel boxes.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from ftc_stats.clip_reader import iter_frames
from ftc_stats.field.project_game import in_loading_zone, load_game_3d

AUTO_END_S = 30.0
TELEOP_START_S = 38.0
MATCH_END_S = 158.0
ROBOT_HALF_IN = 9.0
LEAVE_WALL_CLEAR_IN = 2.0  # center <= 72 - 9 - 2 = 61 in means >2 in clear of perimeter wall
LEAVE_MIN_DISP_IN = 10.0


def _median_xy(pts: list[dict], t0: float, t1: float) -> tuple[float, float] | None:
    sub = [p for p in pts if t0 <= p["t"] <= t1]
    if not sub:
        return None
    return float(np.median([p["x_in"] for p in sub])), float(np.median([p["y_in"] for p in sub]))


def detect_leave_and_park(
    tracks: dict[str, list[dict]],
    *,
    alliance_left: str = "red",
    game: dict | None = None,
) -> dict[str, dict]:
    """Infer per-robot LEAVE (AUTO), AUTO PARK, and TELEOP PARK directly from Stage 3 floor tracks."""
    g = game if game is not None else load_game_3d()
    wall_lim = g["field"]["half_in"] - ROBOT_HALF_IN - LEAVE_WALL_CLEAR_IN
    out: dict[str, dict] = {}

    for tm, pts in tracks.items():
        if not pts:
            out[tm] = {"leave": False, "auto_park": False, "teleop_park": False}
            continue
        al = pts[0]["alliance"]
        p_start = _median_xy(pts, -0.5, 2.0)
        p_auto = _median_xy(pts, AUTO_END_S - 0.5, AUTO_END_S + 1.5)
        p_end = _median_xy(pts, MATCH_END_S - 0.5, MATCH_END_S + 2.5)

        leave = False
        if p_auto is not None:
            clear_of_wall = abs(p_auto[0]) <= wall_lim and abs(p_auto[1]) <= wall_lim
            moved = p_start is not None and math.hypot(p_auto[0] - p_start[0], p_auto[1] - p_start[1]) >= LEAVE_MIN_DISP_IN
            leave = bool(clear_of_wall or moved)

        auto_park = bool(p_auto is not None and in_loading_zone(p_auto[0], p_auto[1], al, alliance_left=alliance_left, game=g))
        teleop_park = bool(p_end is not None and in_loading_zone(p_end[0], p_end[1], al, alliance_left=alliance_left, game=g))
        res = {"leave": leave, "auto_park": auto_park, "teleop_park": teleop_park}
        # A decision window with hidden rows (track.hidden) is not decided: value None, status manual, reason.
        for keys, (t0, t1) in ((("leave", "auto_park"), (AUTO_END_S - 0.5, AUTO_END_S + 1.5)),
                               (("teleop_park",), (MATCH_END_S - 0.5, MATCH_END_S + 2.5))):
            hid = [p for p in pts if t0 <= p["t"] <= t1 and p.get("src") == "hidden"]
            if hid:
                behind = sorted({str(p.get("hidden_behind")) for p in hid})
                for k in keys:
                    res[k] = None
                    res[f"{k}_status"] = "manual"
                    res[f"{k}_reason"] = f"robot hidden (behind {', '.join(behind)}) in {len(hid)} samples of {t0}-{t1} s"
        out[tm] = res
    return out


def detect_hive_tips(
    clip_path: str | Path,
    match_start_s: float,
    hive_rois: dict[str, list[int] | None],
    *,
    fps: float = 10.0,
    min_gap_s: float = 4.0,
    state_window_s: float = 1.0,
    flip_thresh: float = 18.0,
) -> dict[str, list[dict]]:
    """Detect HIVE TIP times by watching ONLY the 3D-projected Red & Blue HIVE ROIs.

    A real TIP swings the bi-stable cell, causing a sustained before-vs-after appearance difference
    (|mean_after - mean_before|) inside the HIVE box, unlike transient balls or passing refs.
    """
    valid = {al: box for al, box in hive_rois.items() if box is not None}
    if not valid:
        return {"red": [], "blue": []}

    # Decode ONLY the union crop of both HIVE boxes (typically ~260x200 px -> ~15x faster than 720p).
    ux0 = min(b[0] for b in valid.values())
    uy0 = min(b[1] for b in valid.values())
    ux1 = max(b[2] for b in valid.values())
    uy1 = max(b[3] for b in valid.values())

    ts: list[float] = []
    crops: dict[str, list[np.ndarray]] = {al: [] for al in valid}
    for fs in iter_frames(clip_path, match_start_s, t_start=0.0, t_end=MATCH_END_S + 2.0,
                          fps=fps, size=(1280, 720), crop=(ux0, uy0, ux1, uy1)):
        ts.append(fs.match_t_s)
        for al, (x0, y0, x1, y1) in valid.items():
            sub = fs.bgr[y0 - uy0 : y1 - uy0, x0 - ux0 : x1 - ux0]
            small = cv2.resize(cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY), (32, 48), interpolation=cv2.INTER_AREA)
            crops[al].append(small.astype(np.float32))

    return score_hive_flip_series(ts, crops, state_window_s=state_window_s, min_gap_s=min_gap_s, flip_thresh=flip_thresh)


def score_hive_flip_series(
    ts: list[float],
    crops: dict[str, list[np.ndarray]],
    *,
    state_window_s: float = 1.0,
    min_gap_s: float = 4.0,
    flip_thresh: float = 18.0,
    crosstalk_dt_s: float = 0.8,
    crosstalk_ratio: float = 0.75,
    crosstalk_max_score: float = 24.0,
) -> dict[str, list[dict]]:
    """Pure peak-detector on cropped HIVE frame sequences with opposite-cell cross-talk & transition guards."""
    out: dict[str, list[dict]] = {"red": [], "blue": []}
    if len(ts) < 5:
        return out
    dt_med = float(np.median(np.diff(ts)))
    win = max(2, int(round(state_window_s / max(dt_med, 1e-3))))

    raw_peaks: dict[str, list[dict]] = {"red": [], "blue": []}
    for al, seq in crops.items():
        if len(seq) < 2 * win + 1:
            continue
        arr = np.stack(seq, axis=0)  # (T, H, W)
        # Sustained state change: median before vs median after is immune to transient flashes (<0.5*win).
        scores = np.zeros(len(arr), dtype=np.float32)
        for k in range(win, len(arr) - win):
            before = np.median(arr[k - win : k], axis=0)
            after = np.median(arr[k + 1 : k + 1 + win], axis=0)
            stab = 0.5 * (float(np.abs(arr[k - win : k] - before).mean()) + float(np.abs(arr[k + 1 : k + 1 + win] - after).mean()))
            diff = float(np.abs(after - before).mean())
            scores[k] = max(0.0, diff - 0.5 * stab)

        # Greedy NMS peak picking by descending score with min_gap_s separation.
        peaks: list[dict] = []
        order = np.argsort(-scores)
        for k in order:
            sc = float(scores[k])
            if sc < flip_thresh:
                break
            t = float(ts[k])
            # Robots cannot shoot during the 8s AUTO->TELEOP transition; require a very strong flip for late-settling cells.
            if AUTO_END_S + 0.5 < t < TELEOP_START_S - 0.5 and sc < 28.0:
                continue
            if all(abs(t - p["t"]) >= min_gap_s for p in peaks):
                phase = "auto" if t < TELEOP_START_S else "teleop"
                peaks.append({"t": round(t, 2), "alliance": al, "phase": phase, "score": round(sc, 2)})
        raw_peaks[al] = sorted(peaks, key=lambda p: p["t"])

    # Suppress opposite-cell cross-talk echoes (shared HIVE frame shake / cell swing overlap).
    for al in ("red", "blue"):
        other = "blue" if al == "red" else "red"
        kept: list[dict] = []
        for p in raw_peaks[al]:
            is_echo = any(
                abs(p["t"] - op["t"]) <= crosstalk_dt_s
                and p["score"] < crosstalk_ratio * op["score"]
                and p["score"] < crosstalk_max_score
                for op in raw_peaks[other]
            )
            if not is_echo:
                kept.append(p)
        out[al] = kept
    return out


def robot_kinematics(
    track: list[dict],
    *,
    alliance: str,
    alliance_left: str = "red",
    game: dict | None = None,
    dead_speed_in_s: float = 3.0,
    dead_min_s: float = 2.0,
) -> dict:
    """Compute gimbal-tuning kinematics (required_gimbal_dps, range, lateral speed) & drive diagnostics."""
    g = game if game is not None else load_game_3d()
    sign = 1.0 if alliance_left == "red" else -1.0
    hx = sign * g["hive"][f"{alliance}_center_x_in"]
    hy = 0.0

    pts = sorted(track, key=lambda p: p["t"])
    if len(pts) < 3:
        return {"trace": [], "summary": {"n_samples": len(pts)}}

    trace: list[dict] = []
    path_len = 0.0
    dead_s = 0.0
    dead_run_start: float | None = None

    for k, p in enumerate(pts):
        p0, p1 = pts[max(0, k - 1)], pts[min(len(pts) - 1, k + 1)]
        dt = max(p1["t"] - p0["t"], 1e-3)
        vx = (p1["x_in"] - p0["x_in"]) / dt
        vy = (p1["y_in"] - p0["y_in"]) / dt
        spd = math.hypot(vx, vy)
        if k > 0:
            path_len += math.hypot(p["x_in"] - pts[k - 1]["x_in"], p["y_in"] - pts[k - 1]["y_in"])

        # Vector from robot to target HIVE center (hx, hy)
        rx, ry = hx - p["x_in"], hy - p["y_in"]
        r2 = max(rx * rx + ry * ry, 16.0)
        rng = math.sqrt(r2)
        bearing_deg = math.degrees(math.atan2(ry, rx))
        # Angular velocity required of a turret keeping aimed at (hx, hy): d(atan2(ry, rx))/dt = (ry*vx - rx*vy) / r^2
        omega_dps = math.degrees((ry * vx - rx * vy) / r2)
        # Lateral velocity perpendicular to HIVE line of sight (critical for lead compensation)
        v_perp = (ry * vx - rx * vy) / rng

        t = float(p["t"])
        in_play = (0.0 <= t <= AUTO_END_S) or (TELEOP_START_S <= t <= MATCH_END_S)
        in_load = in_loading_zone(p["x_in"], p["y_in"], alliance, alliance_left=alliance_left, game=g)
        if in_play and spd < dead_speed_in_s and not in_load:
            if dead_run_start is None:
                dead_run_start = t
        else:
            if dead_run_start is not None:
                dur = t - dead_run_start
                if dur >= dead_min_s:
                    dead_s += dur
                dead_run_start = None

        trace.append({
            "t": round(p["t"], 3),
            "x_in": p["x_in"],
            "y_in": p["y_in"],
            "vx_in_s": round(vx, 1),
            "vy_in_s": round(vy, 1),
            "speed_in_s": round(spd, 1),
            "range_in": round(rng, 1),
            "bearing_deg": round(bearing_deg, 1),
            "v_perp_in_s": round(v_perp, 1),
            "required_gimbal_dps": round(omega_dps, 1),
        })

    if dead_run_start is not None:
        dur = pts[-1]["t"] - dead_run_start
        if dur >= dead_min_s:
            dead_s += dur

    omegas = np.abs([r["required_gimbal_dps"] for r in trace])
    speeds = np.array([r["speed_in_s"] for r in trace])
    return {
        "trace": trace,
        "summary": {
            "n_samples": len(trace),
            "gimbal_dps_p95": round(float(np.percentile(omegas, 95)), 1),
            "gimbal_dps_max": round(float(omegas.max()), 1),
            "speed_p95_in_s": round(float(np.percentile(speeds, 95)), 1),
            "path_length_in": round(path_len, 1),
            "dead_time_s": round(dead_s, 2),
        },
    }
