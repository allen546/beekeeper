"""2D top-down BIOBUZZ field projection renderer (static match summary PNG & side-by-side replay MP4).

Coordinate convention matches `data/field/game_3d.json`:
- Field spans [-72, +72] in on X (left -> right) and [-72, +72] in on Y (near audience -> far wall).
- Top-down canvas places +Y (far wall) at the top and -Y (audience) at the bottom.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from ftc_stats.clip_reader import iter_frames
from ftc_stats.field.project_game import load_game_3d

# Distinct BGR colours for up to 2 robots per alliance
ROBOT_COLORS = {
    "red": [(55, 55, 245), (30, 145, 255)],    # crimson, orange-red
    "blue": [(245, 130, 45), (235, 215, 45)],  # royal blue, cyan
}


def assign_robot_colors(tracks: dict[str, list[dict]]) -> dict[str, tuple[int, int, int]]:
    colors: dict[str, tuple[int, int, int]] = {}
    counts = {"red": 0, "blue": 0}
    for tm in sorted(tracks):
        pts = tracks[tm]
        al = pts[0]["alliance"] if pts else "red"
        pal = ROBOT_COLORS.get(al, [(200, 200, 200)])
        colors[tm] = pal[counts.get(al, 0) % len(pal)]
        counts[al] = counts.get(al, 0) + 1
    return colors


def field_to_px(x_in: float, y_in: float, size: int = 720, pad: int = 36) -> tuple[int, int]:
    """Map field inches [-72, +72] -> top-down image pixels (x right, +y up)."""
    span = size - 2 * pad
    px = pad + (x_in + 72.0) / 144.0 * span
    py = pad + (72.0 - y_in) / 144.0 * span
    return int(round(px)), int(round(py))


def draw_field_canvas(
    size: int = 720,
    *,
    pad: int = 36,
    alliance_left: str = "red",
    game: dict | None = None,
) -> np.ndarray:
    """Draw a clean top-down BIOBUZZ field canvas with tiles, zones, and central HIVE."""
    g = game if game is not None else load_game_3d()
    sign = 1.0 if alliance_left == "red" else -1.0
    img = np.full((size, size, 3), (34, 36, 40), dtype=np.uint8)

    tl = field_to_px(-72.0, 72.0, size, pad)
    br = field_to_px(72.0, -72.0, size, pad)
    cv2.rectangle(img, tl, br, (58, 60, 66), -1)

    # 24-inch tile grid
    for v in range(-48, 72, 24):
        cv2.line(img, field_to_px(-72, v, size, pad), field_to_px(72, v, size, pad), (74, 76, 82), 1)
        cv2.line(img, field_to_px(v, -72, size, pad), field_to_px(v, 72, size, pad), (74, 76, 82), 1)
    # Centerline
    cv2.line(img, field_to_px(0, -72, size, pad), field_to_px(0, 72, size, pad), (105, 108, 114), 1, cv2.LINE_AA)

    # Loading zones & gardens
    zones = g["zones"]
    zone_tint = {"red": (55, 55, 145), "blue": (145, 90, 50)}
    for al in ("red", "blue"):
        z = zones[f"loading_zone_{al}"]
        x0, x1 = sorted([sign * z["x_in"][0], sign * z["x_in"][1]])
        y0, y1 = sorted([sign * z["y_in"][0], sign * z["y_in"][1]])
        p0, p1 = field_to_px(x0, y1, size, pad), field_to_px(x1, y0, size, pad)
        cv2.rectangle(img, p0, p1, zone_tint[al], -1)
        cv2.rectangle(img, p0, p1, ROBOT_COLORS[al][0], 2)
        cv2.putText(img, f"{al[0].upper()} LOAD", (p0[0] + 4, (p0[1] + p1[1]) // 2 + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (230, 230, 230), 1, cv2.LINE_AA)

    # Central HIVE frame + Red/Blue cells
    hv = g["hive"]
    hx, hy = hv["frame_width_x_in"] / 2.0, hv["frame_depth_y_in"] / 2.0
    cv2.rectangle(img, field_to_px(-hx, hy, size, pad), field_to_px(hx, -hy, size, pad), (42, 44, 48), -1)
    cv2.rectangle(img, field_to_px(-hx, hy, size, pad), field_to_px(hx, -hy, size, pad), (150, 155, 165), 2)
    cw, cy = hv["cell_width_x_in"] / 2.0, hv["cell_depth_y_in"] / 2.0
    for al in ("red", "blue"):
        cx = sign * hv[f"{al}_center_x_in"]
        p0, p1 = field_to_px(cx - cw, cy, size, pad), field_to_px(cx + cw, -cy, size, pad)
        cv2.rectangle(img, p0, p1, zone_tint[al], -1)
        cv2.rectangle(img, p0, p1, ROBOT_COLORS[al][0], 2)
    cv2.putText(img, "HIVE", (size // 2 - 19, size // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)

    # Outer perimeter border & labels
    cv2.rectangle(img, tl, br, (190, 195, 200), 2)
    cv2.putText(img, "FAR WALL (+Y)", (size // 2 - 52, pad - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 185, 190), 1, cv2.LINE_AA)
    cv2.putText(img, "AUDIENCE / NEAR (-Y)", (size // 2 - 80, size - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 185, 190), 1, cv2.LINE_AA)
    left_lbl = f"{alliance_left.upper()} (-X)"
    right_lbl = f"{('BLUE' if alliance_left == 'red' else 'RED')} (+X)"
    cv2.putText(img, left_lbl, (pad, pad - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ROBOT_COLORS[alliance_left][0], 1, cv2.LINE_AA)
    cv2.putText(img, right_lbl, (size - pad - 82, pad - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                ROBOT_COLORS["blue" if alliance_left == "red" else "red"][0], 1, cv2.LINE_AA)
    return img


def render_match_summary_2d(
    tracks: dict[str, list[dict]],
    analytics: dict,
    *,
    match_id: str = "",
    alliance_left: str = "red",
    size: int = 720,
    game: dict | None = None,
) -> np.ndarray:
    """Render a static 2D field trajectory + collision map alongside a compact analytics panel."""
    pad = 36
    canvas = draw_field_canvas(size=size, pad=pad, alliance_left=alliance_left, game=game)
    colors = assign_robot_colors(tracks)

    # Draw robot paths (thinner in AUTO, brighter/solid in TELEOP)
    for tm, pts in sorted(tracks.items()):
        if not pts:
            continue
        col = colors[tm]
        pts_s = sorted(pts, key=lambda p: float(p["t"]))
        for a, b in zip(pts_s, pts_s[1:]):
            if float(b["t"]) - float(a["t"]) > 0.5:
                continue
            pa = field_to_px(a["x_in"], a["y_in"], size, pad)
            pb = field_to_px(b["x_in"], b["y_in"], size, pad)
            thick = 1 if float(a["t"]) <= 30.0 else 2
            cv2.line(canvas, pa, pb, col, thick, cv2.LINE_AA)
        # Start circle and end square
        p0 = field_to_px(pts_s[0]["x_in"], pts_s[0]["y_in"], size, pad)
        p1 = field_to_px(pts_s[-1]["x_in"], pts_s[-1]["y_in"], size, pad)
        cv2.circle(canvas, p0, 7, col, -1, cv2.LINE_AA)
        cv2.circle(canvas, p0, 7, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{tm}", (p0[0] + 8, p0[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (p1[0] - 5, p1[1] - 5), (p1[0] + 5, p1[1] + 5), col, -1)
        cv2.rectangle(canvas, (p1[0] - 5, p1[1] - 5), (p1[0] + 5, p1[1] + 5), (255, 255, 255), 1)

    # Draw contact / collision / pin hotspots
    for ep in analytics.get("contacts", []):
        cx, cy = field_to_px(ep["xy_in"][0], ep["xy_in"][1], size, pad)
        if ep["is_pin"]:
            cv2.circle(canvas, (cx, cy), 12, (220, 60, 220), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"PIN {ep['t_start']:.0f}s", (cx + 12, cy + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (245, 160, 245), 1, cv2.LINE_AA)
        elif ep["is_collision"]:
            cv2.drawMarker(canvas, (cx, cy), (0, 235, 255), cv2.MARKER_STAR, 14, 2, cv2.LINE_AA)
            cv2.putText(canvas, f"{ep['t_min']:.0f}s", (cx + 8, cy - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 235, 255), 1, cv2.LINE_AA)

    # Right analytics panel
    panel_w = 460
    panel = np.full((size, panel_w, 3), (26, 28, 32), dtype=np.uint8)
    y = 32
    title = f"{match_id} - 2D Field Analytics" if match_id else "2D Field Analytics"
    cv2.putText(panel, title, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 1, cv2.LINE_AA)
    y += 28
    ms = analytics.get("match_summary", {})
    cv2.putText(
        panel,
        f"Contacts: {ms.get('total_contact_episodes', 0)}  Collisions: {ms.get('collisions_n', 0)}  Pins: {ms.get('pin_episodes_n', 0)}",
        (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 225, 255), 1, cv2.LINE_AA,
    )
    y += 22
    cv2.putText(
        panel,
        f"Opp contact: {ms.get('opp_contact_s', 0):.1f}s   Partner contact: {ms.get('partner_contact_s', 0):.1f}s",
        (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (175, 185, 195), 1, cv2.LINE_AA,
    )
    y += 28
    cv2.line(panel, (16, y), (panel_w - 16, y), (65, 68, 75), 1)
    y += 24

    for tm, r in sorted(analytics.get("per_robot", {}).items()):
        col = colors.get(tm, (200, 200, 200))
        cv2.circle(panel, (24, y - 4), 6, col, -1, cv2.LINE_AA)
        flags = " ".join(k + ("?" if v is None else "") for k, v in (("L", r.get("leave")), ("AP", r.get("auto_park")), ("TP", r.get("teleop_park"))) if v or v is None) or "-"
        cv2.putText(
            panel,
            f"Team {tm} ({r.get('alliance', '?').upper()})  [{flags}]  det:{r.get('det_pct', 0):.0f}%",
            (38, y), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (240, 240, 240), 1, cv2.LINE_AA,
        )
        y += 20
        path_ft = r.get("path_length_in", 0.0) / 12.0
        cv2.putText(
            panel,
            f"  Dist: {path_ft:5.1f}ft  p95:{r.get('speed_p95_in_s', 0):4.1f}in/s  dead:{r.get('dead_time_s', 0):4.1f}s  gimb:{r.get('gimbal_dps_p95', 0):4.0f}dps",
            (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (200, 205, 210), 1, cv2.LINE_AA,
        )
        y += 18
        cv2.putText(
            panel,
            f"  Own:{r.get('own_half_pct', 0):4.0f}%  Hive<60\":{r.get('hive_range_pct', 0):4.0f}%  Load:{r.get('loading_zone_pct', 0):3.0f}%",
            (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (185, 190, 200), 1, cv2.LINE_AA,
        )
        y += 18
        cv2.putText(
            panel,
            f"  Coll:{r.get('collisions_n', 0)}  Opp:{r.get('opp_contact_s', 0):.1f}s ({r.get('opp_contact_episodes', 0)}x)  Pin:{r.get('pin_episodes_n', 0)}  Def:{r.get('defended_s', 0):.1f}s",
            (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (220, 205, 165), 1, cv2.LINE_AA,
        )
        y += 26

    cv2.line(panel, (16, y - 6), (panel_w - 16, y - 6), (65, 68, 75), 1)
    y += 16
    cv2.putText(panel, "Notable Contact / Collision Events:", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
    y += 20
    notable = sorted(
        analytics.get("contacts", []),
        key=lambda e: (not e["is_pin"], not e["is_collision"], -e["duration_s"]),
    )[:10]
    for ep in notable:
        if y > size - 22:
            break
        tag = "PIN" if ep["is_pin"] else ("COLL" if ep["is_collision"] else "CONT")
        kind = "OPP" if ep["kind"] == "opponent" else "PRT"
        col = (245, 150, 245) if ep["is_pin"] else ((0, 235, 255) if ep["is_collision"] else (180, 185, 195))
        line = f"  t={ep['t_start']:5.1f}s ({ep['duration_s']:4.1f}s) {tag}/{kind} {ep['teams'][0]}-{ep['teams'][1]} d={ep['min_dist_in']:.0f}\" v={ep['max_closing_in_s']:.0f}"
        cv2.putText(panel, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.37, col, 1, cv2.LINE_AA)
        y += 17

    cv2.putText(panel, "Legend: circle=start  square=end  *=collision  O=pin", (16, size - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (145, 150, 160), 1, cv2.LINE_AA)
    return np.hstack([canvas, panel])


def draw_hidden_marker(img: np.ndarray, c: tuple[int, int], col, half_box_px: int, err_in: float, size: int, pad: int) -> None:
    """Hidden robot on the 2D map: robot square at 35 % opacity, outline, and a circle of radius err_in."""
    rx, ry = c
    over = img.copy()
    cv2.rectangle(over, (rx - half_box_px, ry - half_box_px), (rx + half_box_px, ry + half_box_px), col, -1)
    cv2.addWeighted(over, 0.35, img, 0.65, 0, dst=img)
    cv2.rectangle(img, (rx - half_box_px, ry - half_box_px), (rx + half_box_px, ry + half_box_px), col, 1)
    r_px = max(half_box_px, int(round(err_in / 144.0 * (size - 2 * pad))))
    cv2.circle(img, (rx, ry), r_px, col, 1, cv2.LINE_AA)


def render_replay_video(
    clip_path: str | Path,
    match_start_s: float,
    tracks: dict[str, list[dict]],
    analytics: dict,
    out_path: str | Path,
    *,
    fps: float = 12.5,
    alliance_left: str = "red",
    match_id: str = "",
    trail_s: float = 2.5,
    game: dict | None = None,
) -> Path:
    """Render synchronized broadcast (left) + 2D top-down field replay (right) to an H.264 MP4."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    size = 720
    pad = 36
    base_field = draw_field_canvas(size=size, pad=pad, alliance_left=alliance_left, game=game)
    colors = assign_robot_colors(tracks)

    # Index track points by sorted timestamps per team
    by_tm = {tm: sorted(pts, key=lambda p: float(p["t"])) for tm, pts in tracks.items() if pts}
    ts_by_tm = {tm: np.array([float(p["t"]) for p in pts], dtype=np.float64) for tm, pts in by_tm.items()}
    contacts = analytics.get("contacts", [])

    # Output frame: 960x540 broadcast + 540x540 2D map = 1500x540 (even dimensions for libx264)
    out_w, out_h = 960 + 540, 540
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{out_w}x{out_h}", "-r", f"{fps:.3f}",
        "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    half_box_px = max(6, int(round(9.0 / 144.0 * (size - 2 * pad))))

    try:
        for fs in iter_frames(clip_path, match_start_s, t_start=0.0, t_end=160.0, fps=fps, size=(1280, 720)):
            t = fs.match_t_s
            cam_vis = fs.bgr.copy()
            f_vis = base_field.copy()

            # Draw active contacts/collisions on 2D map
            active_eps = [ep for ep in contacts if ep["t_start"] - 0.15 <= t <= ep["t_end"] + 0.25]
            for ep in active_eps:
                cx, cy = field_to_px(ep["xy_in"][0], ep["xy_in"][1], size, pad)
                ring_col = (220, 60, 220) if ep["is_pin"] else ((0, 235, 255) if ep["is_collision"] else (120, 220, 120))
                cv2.circle(f_vis, (cx, cy), half_box_px * 2 + 4, ring_col, 3, cv2.LINE_AA)
                lbl = "PIN" if ep["is_pin"] else ("COLLISION" if ep["is_collision"] else "CONTACT")
                cv2.putText(f_vis, lbl, (cx - 28, cy - half_box_px * 2 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, ring_col, 2, cv2.LINE_AA)

            for tm, pts in by_tm.items():
                arr_t = ts_by_tm[tm]
                idx = int(np.searchsorted(arr_t, t))
                cand = [j for j in (idx - 1, idx) if 0 <= j < len(pts)]
                if not cand:
                    continue
                best_j = min(cand, key=lambda j: abs(arr_t[j] - t))
                if abs(arr_t[best_j] - t) > 0.20:
                    continue
                col = colors[tm]
                cur = pts[best_j]

                hidden = cur.get("src") in ("hidden", "bridge")  # not seen: estimated place, drawn faded

                # Broadcast bbox (hidden robot: thin box at its estimated place, label says behind what)
                x1, y1, x2, y2 = [int(round(v)) for v in cur["box"]]
                cv2.rectangle(cam_vis, (x1, y1), (x2, y2), col, 1 if hidden else 2)
                lbl = (f"{tm} hidden ({cur.get('hidden_behind')})" if cur.get("src") == "hidden"
                       else f"{tm} est." if hidden else f"{tm}")
                cv2.putText(cam_vis, lbl, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, col, 2, cv2.LINE_AA)

                # 2D trailing path (last trail_s seconds)
                j0 = int(np.searchsorted(arr_t, t - trail_s))
                for k in range(max(0, j0), best_j):
                    if arr_t[k + 1] - arr_t[k] <= 0.4:
                        pa = field_to_px(pts[k]["x_in"], pts[k]["y_in"], size, pad)
                        pb = field_to_px(pts[k + 1]["x_in"], pts[k + 1]["y_in"], size, pad)
                        cv2.line(f_vis, pa, pb, col, 2, cv2.LINE_AA)

                # 18x18 in robot footprint square on 2D map; hidden: faded square + error circle (err_in)
                rx, ry = field_to_px(cur["x_in"], cur["y_in"], size, pad)
                if hidden:
                    draw_hidden_marker(f_vis, (rx, ry), col, half_box_px, float(cur.get("err_in", 18.0)), size, pad)
                    cv2.putText(f_vis, tm, (rx - 20, ry + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
                    continue
                cv2.rectangle(f_vis, (rx - half_box_px, ry - half_box_px), (rx + half_box_px, ry + half_box_px), col, -1)
                cv2.rectangle(f_vis, (rx - half_box_px, ry - half_box_px), (rx + half_box_px, ry + half_box_px), (255, 255, 255), 2)
                cv2.putText(f_vis, tm, (rx - 20, ry + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

            # Time header
            phase = "AUTO" if t <= 30.0 else ("TRANS" if t < 38.0 else "TELEOP")
            cv2.putText(f_vis, f"{match_id}  t={t:5.1f}s [{phase}]", (16, size - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 240), 1, cv2.LINE_AA)

            left = cv2.resize(cam_vis, (960, out_h), interpolation=cv2.INTER_AREA)
            right = cv2.resize(f_vis, (540, out_h), interpolation=cv2.INTER_AREA)
            proc.stdin.write(np.hstack([left, right]).tobytes())
    finally:
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg video writer failed with exit code {rc}")
    return out_path
