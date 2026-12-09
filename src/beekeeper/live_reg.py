"""I4 part 2: field registration without the future.

The batch (`batch.make_plate_from_clip`) takes a median plate of keyframes over the whole match [0, 158] s. The live
path cannot. Two routes, no guess:
(a) `last_reg`: the last good registration of the same room and view, if the caller has one. It must pass the frozen
    geometry check (`check_field_homography`) with its own overlay band, else status manual.
(b) a plate from the frames around match start (pre-match and early match), median as in the batch, then the frozen
    `locate_band`, `fill_band` and `register_clip_plate`. If the band is not found or the frozen registration is not
    status ok, the result is status manual with the reason and the live tracker outputs no tracks.
Comparison with the batch H: `corner_error`.
"""
from __future__ import annotations

import numpy as np

from ftc_stats.field import params as field_params
from ftc_stats.field.geometry import FIELD_HALF, check_field_homography, to_field, to_image
from ftc_stats.field.plate import fill_band, locate_band
from ftc_stats.field.register import register_clip_plate

PLATE_STEP_S = 0.5  # one plate frame per 0.5 s of stream


def manual(reason: str, band=None) -> dict:
    return {"status": "manual", "ok": False, "H": None, "reason": reason, "overlay_band": list(band) if band else None}


def plate_from_frames(frames_bgr: list[np.ndarray], p: field_params.FieldParams, band=None):
    """Median plate as `batch.make_plate_from_clip`, from frames given in memory. Returns (plate, band, reason)."""
    if len(frames_bgr) < 5:
        return None, None, f"only {len(frames_bgr)} plate frames (< 5): a median of a few frames still holds robots"
    rgb_stack = np.stack([f[..., ::-1] for f in frames_bgr], axis=0)
    if band is None:
        band, _, why = locate_band(rgb_stack, p)
        if band is None:
            return None, None, f"overlay band not found: {why}"
    med = np.median(np.stack(frames_bgr, axis=0), axis=0).astype(np.uint8)
    return np.ascontiguousarray(fill_band(med, band)), band, None


def register_live(plate_frames: list[np.ndarray], event: str, p: field_params.FieldParams,
                  last_reg: dict | None = None) -> dict:
    """Registration for the live path. The result has `live_source`: "last_good" or "plate"."""
    if last_reg is not None:
        if last_reg.get("status") != "ok" or last_reg.get("H") is None or not last_reg.get("camera"):
            return manual("last registration is not status ok")
        band = tuple(last_reg["overlay_band"]) if last_reg.get("overlay_band") else None
        from ftc_stats.field.params import rows_from_band
        bad = check_field_homography(np.asarray(last_reg["H"], dtype=np.float64), (720, 1280), rows_from_band(band, 720))
        if bad is not None:
            return manual(f"last registration fails the geometry check: {bad}", band)
        return {**last_reg, "live_source": "last_good"}
    plate, band, why = plate_from_frames(plate_frames, p)
    if plate is None:
        return manual(why)
    reg = register_clip_plate(plate, event, band, p)
    reg["live_source"] = "plate"
    reg["plate_frames"] = len(plate_frames)
    return reg


def corner_error(H_a, H_b) -> dict:
    """Difference of two floor homographies (field inch -> image pixel) at the 4 field corners (+-72 in).

    pixel: distance between the two image points of each corner. inch: map the image points of A through
    inverse(B) and measure the field-inch distance from the corner (what a position read with B would move).
    """
    Ha, Hb = np.asarray(H_a, dtype=np.float64), np.asarray(H_b, dtype=np.float64)
    f = FIELD_HALF
    corners = np.array([[-f, -f], [f, -f], [f, f], [-f, f]], dtype=np.float64)
    ia, ib = to_image(Ha, corners), to_image(Hb, corners)
    px = np.hypot(*(ia - ib).T)
    back = to_field(Hb, ia)
    inch = np.hypot(*(back - corners).T)
    centre = np.array([[0.0, 0.0]])
    c_in = float(np.hypot(*(to_field(Hb, to_image(Ha, centre)) - centre).T)[0])
    return {"corner_px": [round(float(v), 2) for v in px], "corner_px_max": round(float(px.max()), 2),
            "corner_in": [round(float(v), 2) for v in inch], "corner_in_max": round(float(inch.max()), 2),
            "centre_in": round(c_in, 2)}
