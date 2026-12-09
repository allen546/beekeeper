"""Coarse keyframe scan of one raw file (spec 4.3 step 1, keyframes only; Allen 2026-11-30).

No venue presets: calibrate() finds the match bar's clock box(es) in sampled full-canvas keyframes
(locate.py); scan_file() then decodes, per box, a strip around it at every keyframe. A read counts
only if the red | clock | blue bar is found at that box in the strip (the pre-match preview has a
look-alike countdown but no score panels). Decoding runs in CHUNK_S windows to bound memory.
"""
from __future__ import annotations

import numpy as np

from . import locate, video
from .candidates import Read
from .clock import ClockReader

CHUNK_S = 1800.0
CAL_SAMPLES = 48
CAL_WINDOW_S = 12.0  # > largest keyframe gap measured (8 s, .ts)


def gray(a: np.ndarray) -> np.ndarray:
    return (a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114).astype(np.uint8)


def calibrate(rel: str, duration_s: float, start_s: float = 0.0) -> dict:
    boxes, times = [], []
    for k in range(CAL_SAMPLES):
        t = start_s + (k + 0.5) * duration_s / CAL_SAMPLES
        if t + CAL_WINDOW_S > start_s + duration_s:
            continue
        try:
            frames, pts = video.decode(rel, ss=t, t=CAL_WINDOW_S, keyframes_only=True)
        except RuntimeError:
            continue
        if len(frames):
            boxes.append(locate.find_clock_box(frames[0]))
            times.append(float(pts[0]))
    cal = locate.calibrate(boxes)
    cal["sample_times"] = times
    return cal


def scan_file(rel: str, reader: ClockReader, boxes: list[dict], duration_s: float, start_s: float = 0.0,
              progress=None) -> tuple[list[dict], list[float]]:
    """Rows per (keyframe, box) where the bar is shown: {t, box, icon, value_s}; plus keyframe PTS."""
    rows, kfs = [], set()
    for bi, bd in enumerate(boxes):
        box = locate.Box(bd["w"], bd["h"], bd["x"], bd["y"])
        st, x_in = locate.strip(box)
        t = start_s
        while t < start_s + duration_s:
            n = min(CHUNK_S, start_s + duration_s - t)
            try:
                frames, pts = video.decode(rel, ss=t, t=n, keyframes_only=True, crop=st.crop())
            except RuntimeError as e:
                # no keyframe left in this window: our "not reached" check, or ffmpeg's "received no
                # packets" when the window starts past the last packet (CNSHQ1 p2, r2 2026-11-30)
                if "not reached" in str(e) or "received no packets" in str(e):
                    break
                raise
            for f, p in zip(frames, pts):
                kfs.add(round(float(p), 4))
                if locate.bar_at(f, box, x_in):
                    r = reader.read_box(gray(f[:, x_in:x_in + box.w]))
                    rows.append({"t": float(p), "box": bi, "icon": r.icon, "value_s": r.value_s})
            if progress:
                progress(rel, t, len(rows))
            t += n
    rows.sort(key=lambda r: r["t"])
    return rows, sorted(kfs)


def to_reads(rows: list[dict]) -> list[Read]:
    return [Read(r["t"], r["icon"], r["value_s"]) for r in rows]


def box_for(rows: list[dict], lo: float, hi: float) -> int | None:
    """Box index most read between lo and hi (a candidate's span)."""
    bs = [r["box"] for r in rows if lo <= r["t"] <= hi and r["value_s"] is not None]
    return max(set(bs), key=bs.count) if bs else None
