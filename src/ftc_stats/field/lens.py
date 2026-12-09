"""Lens of a view: bend k and vertical squeeze `aspect` (both data of the reference).

One-number bend (division model): straight = centre + (native - centre) / (1 + k r^2), r = |native - centre| / 640.

"native" px are the 1280x720 picture; "straight" px are where a lens without bend would put the point, so H and the
camera hold there. k < 0 is barrel (wide lens), k = 0 is the identity. Centre (640, 360) (docs/measurements/2026-12-02-s0b-refs.md).
The polynomial model native = straight (1 + k r^2) is not used: at k = -0.2 it has no inverse beyond r = 0.86.
"""
from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np


class Lens(NamedTuple):
    """`aspect` = picture height scale / width scale: 1 for square pixels, 0.75 for a 4:3 feed stretched to 16:9.
    The floor alone cannot show it (H absorbs it); heights and balls do (CAONNYQ, 2026-12-02-s0b-refs.md)."""

    k: float = 0.0
    aspect: float = 1.0
    cy: float = 360.0  # native row of the lens centre; it goes to straight row 360


PLAIN = Lens()

# How the overlay shows the camera feed: (aspect, cy). A person picks one; the pivots show which fits.
LAYOUTS = {"full": (1.0, 360.0),  # square pixels, whole canvas
           "stretch43": (0.75, 360.0),  # 4:3 feed stretched to the whole canvas (CAONNYQ)
           "fit550": (550.0 / 720.0, 275.0)}  # 16:9 feed squeezed into the 550 rows above a bottom bar (USMOKSSWM2)


def lens_of(r: dict) -> Lens:
    """Lens of a fit result, a refs.json entry or a registration result (older ones have none: plain)."""
    return Lens(float(r.get("lens_k") or 0.0), float(r.get("aspect") or 1.0), float(r.get("centre_y") or 360.0))

CENTRE = np.array([640.0, 360.0])
SCALE = 640.0
K_RANGE = (-0.5, 0.3)  # 1 + k r^2 stays positive over the whole picture (r^2 <= 1.32)


def to_straight(pts, lens: Lens) -> np.ndarray:
    """Native px -> straight px, shape (..., 2)."""
    p = np.asarray(pts, dtype=np.float64)
    if lens == PLAIN:
        return p.copy()
    d = (p - [CENTRE[0], lens.cy]) / SCALE / np.array([1.0, lens.aspect])
    return CENTRE + SCALE * d / (1.0 + lens.k * (d ** 2).sum(axis=-1, keepdims=True))


def to_native(pts, lens: Lens) -> np.ndarray:
    """Straight px -> native px (exact inverse). NaN where k > 0 has no solution."""
    p = np.asarray(pts, dtype=np.float64)
    if lens == PLAIN:
        return p.copy()
    u = (p - CENTRE) / SCALE
    with np.errstate(invalid="ignore"):
        r = np.sqrt(1.0 - 4.0 * lens.k * (u ** 2).sum(axis=-1, keepdims=True))
    return np.array([CENTRE[0], lens.cy]) + SCALE * u * 2.0 / (1.0 + r) * np.array([1.0, lens.aspect])


def _grid(shape):
    h, w = shape[:2]
    return np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).astype(np.float64)


def straighten_image(img: np.ndarray, lens: Lens) -> np.ndarray:
    """Native picture resampled to straight px on the same canvas (parts outside the canvas are lost)."""
    if lens == PLAIN:
        return img
    m = np.nan_to_num(to_native(_grid(img.shape), lens), nan=-1e4).astype(np.float32)
    return cv2.remap(img, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def mask_to_native(mask: np.ndarray, lens: Lens) -> np.ndarray:
    """0/255 mask in straight px -> native px."""
    if lens == PLAIN:
        return mask
    m = to_straight(_grid(mask.shape), lens).astype(np.float32)
    return cv2.remap(mask, m[..., 0], m[..., 1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)


def straight_rows(rows, lens: Lens, shape: tuple[int, int] = (720, 1280)):
    """Allowed rows (lo, hi) of the native picture -> the straight rows that hold only allowed picture."""
    if lens == PLAIN:
        return rows
    h, w = shape
    lo, hi = rows[0], h if rows[1] is None else rows[1]
    x = np.arange(w, dtype=np.float64)
    top = to_straight(np.c_[x, np.full(w, float(lo))], lens)[:, 1].max() if lo > 0 else 0
    bot = to_straight(np.c_[x, np.full(w, float(hi))], lens)[:, 1].min() if hi < h else h
    return int(np.clip(np.ceil(top), 0, h)), int(np.clip(np.floor(bot), 0, h))
