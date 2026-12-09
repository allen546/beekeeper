"""One check picture for any registration result: floor grid from H plus the HIVE drawn from the 3D camera.

New module (2026-12-01). Used by the marking tool's preview and by the per-venue check image. HIVE values come from
data/field/game_3d.json: frame box x +-frame_width/2 (24.73), y +-depth/2 (19.475), z 0..pivot_z (43.95); each cell
top is the rectangle of the cell (cell_width_x wide, around +-center_to_center/2) at z = opening_top_z, y +-envelope_y_half.
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import to_image
from .lens import PLAIN, Lens, lens_of, to_native
from .project_game import load_game_3d, project_points_3d

GRID_COLOR, FRAME_COLOR = (255, 220, 0), (0, 255, 0)  # BGR
CELL_COLORS = {"red": (60, 60, 255), "blue": (255, 120, 40)}
_EDGES = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def hive_boxes_3d(game: dict | None = None, *, alliance_left: str = "red") -> dict[str, np.ndarray]:
    """Corner arrays (8, 3) in field inches: "frame" (z 0..pivot) and the two cell tops ("red", "blue"; flat, 4 corners)."""
    g = game if game is not None else load_game_3d()
    hv = g["hive"]
    hx, hy = hv["frame_width_x_in"] / 2.0, hv["frame_depth_y_in"] / 2.0
    frame = np.array([[sx * hx, sy * hy, z] for z in (0.0, hv["pivot_z_in"]) for sy in (-1.0, 1.0) for sx in (-1.0, 1.0)])
    sign = 1.0 if alliance_left == "red" else -1.0
    cw, ey, zt = hv["cell_width_x_in"] / 2.0, hv["envelope_y_half_in"], hv["opening_top_z_in"]
    out = {"frame": frame}
    for alliance, cx in (("red", hv["red_center_x_in"]), ("blue", hv["blue_center_x_in"])):
        c = sign * cx
        out[alliance] = np.array([[c - cw, -ey, zt], [c + cw, -ey, zt], [c + cw, ey, zt], [c - cw, ey, zt]])
    return out


def _poly(img, pts, color, closed=False, thick=1):
    cv2.polylines(img, [np.round(np.asarray(pts)).astype(np.int32).reshape(-1, 1, 2)], closed, color, thick, cv2.LINE_AA)


def render_check(plate_bgr: np.ndarray, H: np.ndarray, camera_params=None, *, marked: list[dict] | None = None,
                 alliance_left: str = "red", game: dict | None = None, label: str | None = None, lens: Lens = PLAIN,
                 pad: tuple[int, int, int, int] = (0, 0, 0, 0)) -> np.ndarray:
    """Copy of the plate with the floor grid (24 in lines of the 144 in field) from H, the HIVE frame box and cell tops
    from the camera (skipped when camera_params is None), and the marked points (green cross) if given. H and the camera
    are in straight px of `lens`, the plate and the marked points in native px. `pad` = black margins (left, top, right,
    bottom) in px, so the drawing continues outside the picture."""
    left, top, right, bottom = pad
    vis = cv2.copyMakeBorder(plate_bgr, top, bottom, left, right, cv2.BORDER_CONSTANT)
    off = np.array([left, top], dtype=np.float64)
    H = np.asarray(H, dtype=np.float64)

    def nat(straight):
        return to_native(straight, lens) + off

    for v in np.arange(-72.0, 73.0, 24.0):
        for a, b in (([-72.0, v], [72.0, v]), ([v, -72.0], [v, 72.0])):
            ends = np.array([a, b])
            t = np.linspace(0, 1, 25 if lens.k else 2)[:, None]
            _poly(vis, nat(to_image(H, ends[0] + t * (ends[1] - ends[0]))), GRID_COLOR)
    if camera_params is not None:
        boxes = hive_boxes_3d(game, alliance_left=alliance_left)
        f = nat(project_points_3d(camera_params, boxes["frame"], plate_bgr.shape[:2]))
        for a, b in _EDGES:
            _poly(vis, f[[a, b]], FRAME_COLOR)
        for alliance in ("red", "blue"):
            _poly(vis, nat(project_points_3d(camera_params, boxes[alliance], plate_bgr.shape[:2])), CELL_COLORS[alliance], True, 2)
    for p in marked or []:
        cv2.drawMarker(vis, tuple(int(round(v)) for v in np.asarray(p["img"]) + off), (0, 255, 0), cv2.MARKER_CROSS, 10, 1)
    if label:
        cv2.putText(vis, label, (8, vis.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def render_result(plate_bgr: np.ndarray, res: dict, **kw) -> np.ndarray:
    """render_check for a register_plate result; a manual result gets its reason written on the plate and no overlay."""
    if res.get("H") is None:
        vis = plate_bgr.copy()
        cv2.putText(vis, f"MANUAL: {res.get('reason')}"[:110], (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
        return vis
    cam = (res.get("camera") or {}).get("params")
    return render_check(plate_bgr, np.asarray(res["H"]), cam, lens=lens_of(res), **kw)
