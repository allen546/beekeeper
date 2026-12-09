"""Unit & fault tests for first-round 2D trajectory analytics and 2D field visualization."""
from __future__ import annotations

import numpy as np

from ftc_stats.stats.analytics import analyze_match_tracks, detect_contacts
from ftc_stats.track.viz2d import draw_field_canvas, render_match_summary_2d


def _pt(t: float, tm: str, al: str, x: float, y: float, src: str = "det") -> dict:
    return {"t": round(float(t), 4), "team": tm, "alliance": al, "x_in": round(float(x), 2), "y_in": round(float(y), 2), "box": [0, 0, 20, 20], "conf": 0.9, "src": src}


def test_collision_vs_gentle_pass_and_pin_and_transition_exclusion() -> None:
    ts = np.arange(0.0, 160.0, 0.08)
    tracks: dict[str, list[dict]] = {"1001": [], "1002": [], "2001": [], "2002": []}

    # Smooth piecewise-linear trajectories (no teleports) for 1001 (red) and 2001 (blue):
    # - t=8..12s (AUTO): head-on ram at (0, 20), closing at 40 in/s -> COLLISION
    # - t=30..38s (TRANSITION): sit 16 in apart -> MUST NOT count as contact, pin, or dead time
    # - t=50..56s (TELEOP): 2001 slowly closes and pins 1001 stationary for 6 s on Red half -> PIN + pin_5s + defended_s
    # - t=76..86s (TELEOP): gentle slow side-by-side pass at 5 in/s (min dist 19 in) -> contact, NOT collision, NOT pin
    knots_1001 = [
        (0.0, -35.0, 20.0), (8.0, -35.0, 20.0), (9.5, -5.0, 20.0), (11.0, -35.0, 20.0),
        (29.0, -35.0, -30.0), (30.5, -8.0, -30.0), (37.5, -8.0, -30.0), (39.0, -35.0, -30.0),
        (45.0, -35.0, 0.0), (58.0, -35.0, 0.0), (65.0, -35.0, -40.0),
        (76.0, -35.0, -40.0), (86.0, -35.0, -40.0), (160.0, -35.0, -40.0),
    ]
    knots_2001 = [
        (0.0, 35.0, 20.0), (8.0, 35.0, 20.0), (9.5, 5.0, 20.0), (11.0, 35.0, 20.0),
        (29.0, 35.0, -30.0), (30.5, 8.0, -30.0), (37.5, 8.0, -30.0), (39.0, 35.0, -30.0),
        (45.0, 15.0, 0.0), (50.0, -17.0, 0.0), (56.0, -17.0, 0.0), (65.0, 20.0, -40.0),
        (76.0, -16.0, -65.0), (79.5, -16.0, -15.0), (95.0, 35.0, -15.0), (160.0, 35.0, -15.0),
    ]

    def _interp_knot(knots: list[tuple[float, float, float]], t: float) -> tuple[float, float]:
        for (t0, x0, y0), (t1, x1, y1) in zip(knots, knots[1:]):
            if t0 <= t <= t1:
                u = (t - t0) / max(t1 - t0, 1e-6)
                return x0 + u * (x1 - x0), y0 + u * (y1 - y0)
        return knots[-1][1], knots[-1][2]

    for t in ts:
        p1 = _interp_knot(knots_1001, float(t))
        p2 = _interp_knot(knots_2001, float(t))
        tracks["1001"].append(_pt(t, "1001", "red", p1[0], p1[1]))
        tracks["2001"].append(_pt(t, "2001", "blue", p2[0], p2[1]))
        tracks["1002"].append(_pt(t, "1002", "red", -65.0, 36.0))   # inside Red loading zone (>30 in from 1001)
        tracks["2002"].append(_pt(t, "2002", "blue", 65.0, -36.0))   # inside Blue loading zone

    eps = detect_contacts(tracks)
    # Exactly 3 active-play episodes (collision in AUTO, 6s pin in TELEOP, gentle pass in TELEOP); transition ignored!
    assert len(eps) == 3, f"Unexpected episodes: {eps}"
    assert all(e["phase"] != "transition" for e in eps)

    auto_coll = next(e for e in eps if e["phase"] == "auto")
    assert auto_coll["is_collision"] is True
    assert auto_coll["is_pin"] is False
    assert auto_coll["kind"] == "opponent"
    assert auto_coll["det_frac"] == 1.0

    pin_ep = next(e for e in eps if 48.0 <= e["t_start"] <= 51.0)
    assert pin_ep["is_pin"] is True
    assert pin_ep["pin_5s"] is True
    assert pin_ep["duration_s"] >= 5.5

    gentle = next(e for e in eps if e["t_start"] >= 75.0)
    assert gentle["is_collision"] is False
    assert gentle["is_pin"] is False

    an = analyze_match_tracks(tracks, alliance_left="red")
    assert an["match_summary"]["collisions_n"] == 1
    assert an["match_summary"]["pin_episodes_n"] == 1
    assert an["per_robot"]["1001"]["defended_s"] >= 5.5
    assert an["per_robot"]["1002"]["auto_park"] is True
    assert an["per_robot"]["1002"]["loading_zone_pct"] == 100.0
    assert an["per_robot"]["1002"]["dead_time_s"] == 0.0  # loading zone is not dead time

    # Render 2D canvas & match summary PNG cleanly
    canvas = draw_field_canvas(size=400, alliance_left="blue")
    assert canvas.shape == (400, 400, 3)
    summary_img = render_match_summary_2d(tracks, an, match_id="TEST-Q001", alliance_left="red")
    assert summary_img.shape == (720, 720 + 460, 3)


def test_transition_only_stationary_robot_has_zero_dead_time() -> None:
    """Fault test: a robot moving continuously in AUTO and TELEOP but stopped during 30..38s must have dead_time_s == 0."""
    ts = np.arange(0.0, 158.0, 0.1)
    pts = []
    for t in ts:
        if 30.0 < t < 38.0:
            x, y = -20.0, 0.0  # stopped for full 8s transition
        else:
            x, y = -20.0 + 15.0 * np.sin(0.8 * t), 20.0 * np.cos(0.8 * t)  # continuously moving ~15 in/s
        pts.append(_pt(t, "1001", "red", float(x), float(y)))
    an = analyze_match_tracks({"1001": pts}, alliance_left="red")
    assert an["per_robot"]["1001"]["dead_time_s"] == 0.0


def test_box_shrinkage_stabilization_prevents_fake_movement_and_collision() -> None:
    """Fault test: a stationary robot whose box shrinks from bottom/side occlusion must not jump or fire a collision."""
    from ftc_stats.field import camera, geometry, marked, params
    from ftc_stats.track.detect import CUBE_HALF_IN
    from ftc_stats.track.solve import stabilize_tracks_projection

    ref = params.load_refs()[0]
    H = np.asarray(ref["H"], dtype=np.float64)
    cam = marked.camera_for_floor_h(H, (720, 1280))
    assert cam is not None
    cam_params = cam["params"]

    # Place a stationary robot at (30, -35); project its true box ~120x120 px.
    cx, y2 = geometry.to_image(H, [30.0, -35.0 - CUBE_HALF_IN])
    true_box = [float(cx - 60.0), float(y2 - 120.0), float(cx + 60.0), float(y2)]

    pts = []
    for k in range(20):
        t = round(k * 0.08, 4)
        if 10 <= k <= 14:
            # Bottom occluded by +45 px (y2 moves up, y1 stays put) and left clipped +25 px -> raw projection jumps!
            box = [true_box[0] + 25.0, true_box[1], true_box[2], true_box[3] - 45.0]
        else:
            box = list(true_box)
        fx_e, fy_e = geometry.to_field(H, [0.5 * (box[0] + box[2]), box[3]])
        pts.append({
            "t": t, "team": "1001", "alliance": "red",
            "x_in": round(float(fx_e), 2), "y_in": round(float(fy_e + CUBE_HALF_IN), 2),
            "box": [round(v, 1) for v in box], "conf": 0.9, "src": "det",
        })

    # Confirm the raw unstabilized track actually jumped > 10 in during occlusion!
    raw_jump = max(abs(p["y_in"] - pts[0]["y_in"]) for p in pts[10:15])
    assert raw_jump > 10.0

    stab = stabilize_tracks_projection({"1001": pts}, H, cam_params)["1001"]
    # After stabilization, the occluded frames must be flagged and stay within 3 in of true stationary position!
    assert all("bottom" in p.get("occ_edges", []) for p in stab[10:15])
    stab_jump = max(abs(p["y_in"] - stab[0]["y_in"]) for p in stab[10:15])
    assert stab_jump < 3.0, f"Stabilized robot still jumped {stab_jump:.1f} in"

