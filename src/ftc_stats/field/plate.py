"""Median background plate of a match clip, for this repo's cut clips.

New module. The archive's make_plate (/Users/allen/Desktop/ftcscout, branch rewrite, commit
82a12cccfd53089386c2821eab5b8f181e6be511, src/ftcscout/field.py L167-200) took one frame per 2.5 s
(ffmpeg fps=0.4, full decode) of a 1280x720 clip and kept the overlay in the plate. This one takes the
KEYFRAMES only (`-skip_frame nokey`, ftc_stats.stage1.video.decode): far cheaper, but fewer frames
(about one per GOP, not one per 2.5 s), so a robot that sits still across the keyframes stays in the
median. Frames are scaled to the 1280x720 canvas by the decoder.

The match bar position is not fixed: it is located per keyframe (stage1.locate.find_clock_box) and
the excluded row band is the median over the frames that found it. The band rows of the plate are
overwritten with the nearest row outside the band (no content, no artificial edge); the registration
ignores them anyway (rows argument).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import FieldParams, band_from_box


@dataclass
class Plate:
    bgr: np.ndarray  # 720x1280x3 uint8, band rows filled
    band: tuple[int, int] | None  # excluded rows [b0, b1); None when the bar was not found
    n_frames: int  # keyframes used for the median
    n_bar: int  # keyframes in which the bar was found
    reason: str | None  # why band is None


def locate_band(frames_rgb: np.ndarray, p: FieldParams) -> tuple[tuple[int, int] | None, int, str | None]:
    """Excluded band from the clock boxes of all frames: the median box, and how many frames found one.

    None (with a reason) when no frame finds a box or the boxes disagree by more than 8 rows.
    """
    from ftc_stats.stage1.locate import find_clock_box

    h = frames_rgb.shape[1]
    bands = []
    for f in frames_rgb:
        box = find_clock_box(f)
        if box is not None:
            bands.append(band_from_box(box, h, p.band_pad_px, p.band_bottom_title_px))
    if not bands:
        return None, 0, "match bar not found in any keyframe"
    arr = np.array(bands)
    band = (int(np.median(arr[:, 0])), int(np.median(arr[:, 1])))
    if (arr.max(0) - arr.min(0)).max() > 8:
        return None, len(bands), f"match bar rows differ between keyframes ({arr.min(0).tolist()}..{arr.max(0).tolist()})"
    return band, len(bands), None


def fill_band(img: np.ndarray, band: tuple[int, int]) -> np.ndarray:
    """Overwrite rows [b0, b1) with the nearest row outside the band."""
    out = img.copy()
    b0, b1 = band
    h = out.shape[0]
    if b0 <= 0:
        out[:b1] = out[b1]
    elif b1 >= h:
        out[b0:] = out[b0 - 1]
    else:
        raise ValueError(f"band {band} is in the middle of the frame")
    return out


def make_plate(rel: str, p: FieldParams, *, band: tuple[int, int] | None = None, min_frames: int = 5) -> Plate:
    """Median plate of the clip `rel` (relative to FTC_RAW_ROOT), keyframes only.

    `band` overrides the located bar band (for example from a per-clip record). Fewer than `min_frames`
    keyframes raises: a median of a few frames still contains robots.
    """
    from ftc_stats.stage1 import video

    frames, _ = video.decode(rel, keyframes_only=True)  # rgb24 on the 1280x720 canvas
    if len(frames) < min_frames:
        raise RuntimeError(f"{rel}: only {len(frames)} keyframes (< {min_frames}); cannot form a background median")
    n_bar, reason = len(frames), None
    if band is None:
        band, n_bar, reason = locate_band(frames, p)
    med_bgr = np.median(frames, axis=0).astype(np.uint8)[..., ::-1]
    if band is not None:
        med_bgr = fill_band(med_bgr, band)
    return Plate(np.ascontiguousarray(med_bgr), band, len(frames), n_bar, reason)
