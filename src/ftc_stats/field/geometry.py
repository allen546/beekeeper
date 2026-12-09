"""Field geometry, homography helpers and the geometry sanity check.

Ported unchanged in method from the archive: /Users/allen/Desktop/ftcscout, branch rewrite,
commit 82a12cccfd53089386c2821eab5b8f181e6be511, file src/ftcscout/field.py (L33-36, L71-95, L104-105, L122-160, L222-248, L297-357).
Changes: the overlay rows (archive global _ROWS) are the explicit argument `rows`; venue constants come
from FieldParams (data/field/params.json). Everything else is the archive text.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .params import Rows, lohi

FIELD_HALF = 72.0  # 144 x 144 in field, origin at center
TILE_IN = 24.0
HIVE_HALF_X = 24.73  # 49.46 / 2
HIVE_HALF_Y = 19.475  # 38.95 / 2

LINE_SIDES = ("far", "left", "right")
FIELD_LINES_H = {
    "far": np.array([0.0, 1.0, -FIELD_HALF]),
    "near": np.array([0.0, 1.0, FIELD_HALF]),
    "left": np.array([1.0, 0.0, FIELD_HALF]),
    "right": np.array([1.0, 0.0, -FIELD_HALF]),
}
LINE_SPANS = {
    "far": (lambda t: (t, FIELD_HALF), (0.0, 1.0)),
    "near": (lambda t: (t, -FIELD_HALF), (0.0, -1.0)),
    "left": (lambda t: (-FIELD_HALF, t), (-1.0, 0.0)),
    "right": (lambda t: (FIELD_HALF, t), (1.0, 0.0)),
}
HIVE_FRONT_FEET = np.array(
    [[-HIVE_HALF_X, -HIVE_HALF_Y], [HIVE_HALF_X, -HIVE_HALF_Y]],
    dtype=np.float64,
)
REFINE_GUARD_POINTS_FLD = np.vstack([
    np.array([[x, y] for x in range(-72, 73, 24) for y in range(-72, 73, 24)], dtype=np.float64),
    HIVE_FRONT_FEET,
])
RAIL_Y = -FIELD_HALF


def load(path: str | Path) -> np.ndarray:
    """Load a 3x3 image-to-field homography from a registration JSON file."""
    data = json.loads(Path(path).read_text())
    if not data.get("ok", True):
        raise ValueError(f"Registration in {path} is not ok: {data.get('reason')}")
    H = data.get("H")
    if H is None:
        raise ValueError(f"No homography H in {path}")
    arr = np.asarray(H, dtype=np.float64)
    if arr.shape != (3, 3):
        raise ValueError(f"Expected 3x3 H in {path}, got {arr.shape}")
    return arr


def _apply_homography(H: np.ndarray, pts) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected (2,) or (N, 2) points, got {arr.shape}")
    ones = np.ones((arr.shape[0], 1), dtype=np.float64)
    hom = (H @ np.hstack([arr, ones]).T).T
    w = hom[:, 2:3]
    # Avoid division by zero; callers/sanity checks inspect large/inf values if w == 0.
    w_safe = np.where(np.abs(w) < 1e-12, 1e-12, w)
    out = hom[:, :2] / w_safe
    return out[0] if single else out


def to_field(H: np.ndarray, pts) -> np.ndarray:
    """Map image pixel coordinates (x, y) to field coordinates (X, Y) in inches."""
    return _apply_homography(np.asarray(H, dtype=np.float64), pts)


def to_image(H: np.ndarray, pts) -> np.ndarray:
    """Map field coordinates (X, Y) in inches to image pixel coordinates (x, y)."""
    H_inv = np.linalg.inv(np.asarray(H, dtype=np.float64))
    return _apply_homography(H_inv, pts)


def check_field_homography(H: np.ndarray, img_shape: tuple[int, int], rows: Rows) -> str | None:
    """Return None if H is geometrically plausible for a 1280x720-like field view, else a reason."""
    h, w = img_shape
    lo, _hi = lohi(rows, h)
    if not np.all(np.isfinite(H)):
        return "non-finite homography"
    det = float(np.linalg.det(H))
    if abs(det) < 1e-12:
        return "singular homography"

    H_inv = np.linalg.inv(H)
    if abs(H_inv[2, 2]) < 1e-12:
        return "singular inverse homography"
    # Normalize sign so field center (0, 0) has positive projective depth w > 0
    if H_inv[2, 2] < 0:
        H_inv = -H_inv
    corners_fld = np.array([
        [-FIELD_HALF, FIELD_HALF],   # 0: far-left
        [FIELD_HALF, FIELD_HALF],    # 1: far-right
        [FIELD_HALF, -FIELD_HALF],   # 2: near-right
        [-FIELD_HALF, -FIELD_HALF],  # 3: near-left
    ], dtype=np.float64)

    # Check w > 0 for all corners (none behind camera)
    ones = np.ones((4, 1), dtype=np.float64)
    hom = (H_inv @ np.hstack([corners_fld, ones]).T).T
    if np.any(hom[:, 2] <= 1e-6):
        return "field corner projects behind camera"

    pts = hom[:, :2] / hom[:, 2:3]

    # Signed area in image coords (clockwise in image y-down: far-left -> far-right -> near-right -> near-left > 0)
    x, y = pts[:, 0], pts[:, 1]
    signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if signed_area <= 0:
        return f"flipped field orientation (area={signed_area:.1f})"

    # Convexity check: cross products of consecutive edges must all have same sign
    edges = np.roll(pts, -1, axis=0) - pts
    crosses = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    if np.any(crosses <= 0):
        return "non-convex or self-intersecting field quad"

    # Perspective & scale checks
    far_w = float(np.linalg.norm(pts[1] - pts[0]))
    near_w = float(np.linalg.norm(pts[2] - pts[3]))
    if far_w < w * 0.15 or near_w < w * 0.35:
        return f"field squeezed too narrow (far_w={far_w:.0f}, near_w={near_w:.0f})"
    if near_w <= far_w * 1.05:
        return f"missing perspective foreshortening (far_w={far_w:.0f}, near_w={near_w:.0f})"
    if signed_area < (w * h) * 0.10 or signed_area > (w * h) * 2.5:
        return f"implausible field area ({signed_area:.0f} px^2)"

    # Far edge should be above near edge in image (smaller y)
    far_y = 0.5 * (pts[0, 1] + pts[1, 1])
    near_y = 0.5 * (pts[2, 1] + pts[3, 1])
    if far_y >= near_y - 40:
        return f"far edge not above near edge (far_y={far_y:.0f}, near_y={near_y:.0f})"
    if far_y < lo - 30:
        return f"far edge inside overlay (far_y={far_y:.0f})"

    return None


def line_resid_px(H: np.ndarray, side: str, pts: np.ndarray) -> np.ndarray:
    """Signed perpendicular pixel distances from image points to the projected field line (archive _line_resid_px, L553-556)."""
    line = H.T @ FIELD_LINES_H[side]
    return (pts @ line[:2] + line[2]) / np.hypot(line[0], line[1])
