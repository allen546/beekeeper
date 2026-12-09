"""Project BIOBUZZ 3D field structures (HIVEs, cell entry zones, LOADING ZONES) via Stage 2 camera.

Loads exact official dimensions from data/field/game_3d.json and maps them to image pixel ROIs
clipped against the match overlay band so Stage 4 never needs per-venue hardcoded pixel boxes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .camera import _project3, camera_matrix
from .lens import PLAIN, Lens, to_native
from .params import FIELD_DATA, Band, lohi, rows_from_band


def load_game_3d(path: str | Path | None = None) -> dict:
    p = Path(path) if path else FIELD_DATA / "game_3d.json"
    return json.loads(p.read_text())


def project_points_3d(
    cam_params: np.ndarray | list[float],
    pts_3d: np.ndarray | list,
    img_shape: tuple[int, int] = (720, 1280),
    lens: Lens = PLAIN,
) -> np.ndarray:
    """Project (N, 3) field-inch points [X, Y, Z] into (N, 2) picture pixels (native px of `lens`; straight px when plain)."""
    P = camera_matrix(np.asarray(cam_params, dtype=np.float64), img_shape)
    return to_native(_project3(P, np.asarray(pts_3d, dtype=np.float64).reshape(-1, 3)), lens)


def _clip_box(pts_2d: np.ndarray, w: int, lo: int, hi: int, pad: int) -> list[int] | None:
    x0 = max(0, int(np.floor(pts_2d[:, 0].min())) - pad)
    x1 = min(w, int(np.ceil(pts_2d[:, 0].max())) + pad)
    y0 = max(lo, int(np.floor(pts_2d[:, 1].min())) - pad)
    y1 = min(hi, int(np.ceil(pts_2d[:, 1].max())) + pad)
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0, y0, x1, y1]


def _box_corners_3d(cx: float, half_x: float, half_y: float, z0: float, z1: float) -> np.ndarray:
    return np.array(
        [[cx + sx * half_x, sy * half_y, z] for z in (z0, z1) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)],
        dtype=np.float64,
    )


def project_game_rois(
    cam_params: np.ndarray | list[float],
    *,
    img_shape: tuple[int, int] = (720, 1280),
    overlay_band: Band | None = None,
    alliance_left: str = "red",
    pad_px: int = 4,
    game: dict | None = None,
    lens: Lens = PLAIN,
) -> dict:
    """Project Red/Blue HIVE ROIs, upward cell entry ROIs, and LOADING ZONE polygons into pixels.

    ROIs are [x0, y0, x1, y1] clipped to the non-overlay region [lo, hi) x [0, w].
    Set `alliance_left="blue"` when the camera views Blue on the left (e.g. USRINKS).
    """
    if alliance_left not in ("red", "blue"):
        raise ValueError(f"alliance_left must be 'red' or 'blue', got {alliance_left!r}")
    g = game if game is not None else load_game_3d()
    h, w = img_shape
    lo, hi = lohi(rows_from_band(overlay_band, h), h)
    sign = 1.0 if alliance_left == "red" else -1.0

    hv = g["hive"]
    half_x = hv["cell_width_x_in"] / 2.0
    half_y = hv["envelope_y_half_in"]
    ez0, ez1 = hv["entry_z_range_in"]

    centers = {
        "red": sign * hv["red_center_x_in"],
        "blue": sign * hv["blue_center_x_in"],
    }

    hive_rois: dict[str, list[int] | None] = {}
    entry_rois: dict[str, list[int] | None] = {}
    for alliance, cx in centers.items():
        h_pts = project_points_3d(cam_params, _box_corners_3d(cx, half_x, half_y, hv["bottom_z_in"], hv["opening_top_z_in"]), img_shape, lens)
        e_pts = project_points_3d(cam_params, _box_corners_3d(cx, half_x, half_y, ez0, ez1), img_shape, lens)
        hive_rois[alliance] = _clip_box(h_pts, w, lo, hi, pad_px)
        entry_rois[alliance] = _clip_box(e_pts, w, lo, hi, pad_px)

    fw_half = hv["frame_width_x_in"] / 2.0
    piv_pts = project_points_3d(cam_params, [[-fw_half, 0.0, hv["pivot_z_in"]], [fw_half, 0.0, hv["pivot_z_in"]]], img_shape, lens)

    zones = g["zones"]
    loading_zones_px: dict[str, list[list[float]]] = {}
    for alliance in ("red", "blue"):
        z = zones[f"loading_zone_{alliance}"]
        xs = sorted([sign * z["x_in"][0], sign * z["x_in"][1]])
        ys = sorted([sign * z["y_in"][0], sign * z["y_in"][1]])
        poly3 = [[xs[0], ys[0], 0.0], [xs[1], ys[0], 0.0], [xs[1], ys[1], 0.0], [xs[0], ys[1], 0.0]]
        loading_zones_px[alliance] = np.round(project_points_3d(cam_params, poly3, img_shape, lens), 1).tolist()

    return {
        "alliance_left": alliance_left,
        "allowed_rows": [lo, hi],
        "hive_rois": hive_rois,
        "entry_rois": entry_rois,
        "pivot_line_px": np.round(piv_pts, 1).tolist(),
        "loading_zones_px": loading_zones_px,
    }


def in_loading_zone(
    x_in: float,
    y_in: float,
    alliance: str,
    *,
    alliance_left: str = "red",
    robot_half_in: float = 9.0,
    game: dict | None = None,
) -> bool:
    """True if an 18x18 in robot centered at (x_in, y_in) overlaps its alliance's LOADING ZONE (PARK)."""
    if alliance not in ("red", "blue") or alliance_left not in ("red", "blue"):
        raise ValueError(f"bad alliance={alliance!r} or alliance_left={alliance_left!r}")
    g = game if game is not None else load_game_3d()
    sign = 1.0 if alliance_left == "red" else -1.0
    z = g["zones"][f"loading_zone_{alliance}"]
    x0, x1 = sorted([sign * z["x_in"][0], sign * z["x_in"][1]])
    y0, y1 = sorted([sign * z["y_in"][0], sign * z["y_in"][1]])
    return (x_in + robot_half_in >= x0 and x_in - robot_half_in <= x1
            and y_in + robot_half_in >= y0 and y_in - robot_half_in <= y1)
