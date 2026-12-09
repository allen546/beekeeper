"""Find the FTC Live match bar in a file, at any position and scale (no venue presets).

The BIOBUZZ match bar always has a white clock box directly between the red and the blue alliance
score panels. Per row of a frame, look for: red run | white run | blue run, adjacent (<= GAP px), with
plausible widths. Rows that agree on the white run's x-range form the clock box. Over sampled
keyframes, the most common box (by rounded x, y, w, h) is the file's calibration; a second box with
comparable support means the layout changed within the file and is reported, not merged.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

GAP = 4
MIN_PANEL = 30  # px on the 1280x720 canvas
WHITE_W = (70, 260)
MIN_ROWS = 25
MIN_WHITE = 0.15  # bold digits leave ~26 % white on their rows (USCALAESS2 2:02)


@dataclass(frozen=True)
class Box:
    w: int
    h: int
    x: int
    y: int

    def crop(self) -> tuple[int, int, int, int]:
        return self.w, self.h, self.x, self.y


def masks(f: np.ndarray):
    r, g, b = (f[..., i].astype(np.int16) for i in range(3))
    red = (r > 140) & (g < 100) & (b < 100)
    blue = (b > 110) & (r < 80) & (g < 150)
    white = (r > 195) & (g > 195) & (b > 195) & (np.abs(r - b) < 30)
    return red, blue, white


def _runs(row: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.r_[0, row.astype(np.int8), 0])
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def find_clock_box(f: np.ndarray) -> Box | None:
    """Clock box in one RGB canvas frame, or None.

    Per row: a red run (>= MIN_PANEL) ending at a, then a blue run (>= MIN_PANEL) starting at b with
    b - a in WHITE_W, and between them no red or blue and >= MIN_WHITE white (digits and icon are dark).
    """
    red, blue, white = masks(f)
    hits: dict[tuple[int, int], list[int]] = {}
    for y in range(f.shape[0]):
        reds = [r for r in _runs(red[y]) if r[1] - r[0] >= MIN_PANEL]
        if not reds:
            continue
        blues = [r for r in _runs(blue[y]) if r[1] - r[0] >= MIN_PANEL]
        for _, a in reds:
            for b, _ in blues:
                if not WHITE_W[0] <= b - a <= WHITE_W[1]:
                    continue
                mid = slice(a + GAP, b - GAP)
                if red[y, mid].any() or blue[y, mid].any() or white[y, mid].mean() < MIN_WHITE:
                    continue
                hits.setdefault((int(a) // 4, int(b) // 4), []).append(y)
    if not hits:
        return None
    key, ys = max(hits.items(), key=lambda kv: len(kv[1]))
    a, b = key[0] * 4, key[1] * 4
    ys = sorted(ys)
    best, cur = [ys[0]], [ys[0]]
    for p, q in zip(ys, ys[1:]):
        cur = cur + [q] if q - p <= 3 else [q]
        if len(cur) > len(best):
            best = cur
    # extend up/down: white score digits can break one panel's run next to the box, so a row
    # needs a clear middle and either panel touching the box
    mid = slice(a + GAP, b - GAP)

    def ok(y):
        return (not red[y, mid].any() and not blue[y, mid].any() and white[y, mid].mean() >= MIN_WHITE
                and (red[y, max(a - 8, 0):a + 4].any() or blue[y, max(b - 4, 0):b + 8].any()))
    y0, y1 = best[0], best[-1]
    while y0 > 0 and ok(y0 - 1):
        y0 -= 1
    while y1 < f.shape[0] - 1 and ok(y1 + 1):
        y1 += 1
    best = [y0, y1]
    x0, x1 = a, b
    w = (x1 - x0) // 2 * 2
    h = (best[-1] + 1 - best[0]) // 2 * 2
    return Box(w, h, x0, best[0])


MIN_SUPPORT = 3
STRIP_MARGIN = 40  # px of panel kept on each side of the clock box in scan strips


def calibrate(boxes: list[Box | None]) -> dict:
    """Group the boxes found in sampled frames (rounded to 8 px). Every group with >= MIN_SUPPORT
    frames is a layout of this file (a file may switch layouts); fewer frames are reported, not used."""
    found = [b for b in boxes if b is not None]
    out = {"sampled": len(boxes), "found": len(found), "boxes": [], "unused_groups": []}
    keyf = lambda b: (round(b.x / 8), round(b.y / 8), round(b.w / 8), round(b.h / 8))
    for k, n in Counter(keyf(b) for b in found).most_common():
        members = [b for b in found if keyf(b) == k]
        med = Box(*(int(np.median([getattr(b, a) for b in members])) // 2 * 2 for a in ("w", "h", "x", "y")))
        (out["boxes"] if n >= MIN_SUPPORT else out["unused_groups"]).append({**med.__dict__, "support": n})
    out["status"] = "ok" if out["boxes"] else "manual"
    if not out["boxes"]:
        out["reason"] = "no_match_bar_found"
    return out


def strip(box: Box, canvas_w: int = 1280) -> tuple[Box, int]:
    """Crop around the clock box that keeps STRIP_MARGIN px of both score panels; returns
    (strip crop, x of the clock box inside the strip)."""
    x0 = max(box.x - STRIP_MARGIN, 0)
    x1 = min(box.x + box.w + STRIP_MARGIN, canvas_w)
    w = (x1 - x0) // 2 * 2
    return Box(w, box.h, x0, box.y), box.x - x0


def bar_at(strip_frame: np.ndarray, box: Box, x_in: int, tol: int = 8) -> bool:
    """True if the match bar (red | clock | blue) is shown at the calibrated box in a scan strip."""
    b = find_clock_box(strip_frame)
    return (b is not None and abs(b.x - x_in) <= tol and abs(b.w - box.w) <= tol
            and b.h >= box.h // 2)
