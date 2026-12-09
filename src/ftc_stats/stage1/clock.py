"""Read the FTC Live match bar: bar presence, period icon and clock value (one reader for all stages).

The clock box position comes from locate.calibrate (per file, any position/scale); templates are
data: data/overlay/clock_glyphs.npz (built by scripts/overlay/build_glyphs.py from
data/overlay/labels.json, train events from data/splits.json).

Reading a clock box (gray, canvas pixels):
  icon   : NCC of the icon area against robot / hand / gamepad templates; "none" if little ink.
  digits : dark ink on the white box -> column runs of ink; expect M, ':', S1, S2 (digits are
           tabular, the colon is the narrow run). Each digit crop is resized to GLYPH and matched by
           NCC against 0-9; a digit below MIN_NCC or without a clear margin makes the read None
           (never a guess).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

GLYPHS = Path("data/overlay/clock_glyphs.npz")
GLYPH = (16, 24)  # w, h of a normalised digit
ICON = (24, 24)
MIN_NCC = 0.80
MIN_MARGIN = 0.04
ICON_MIN_NCC = 0.6


@dataclass(frozen=True)
class ClockRead:
    icon: str | None  # robot | hand | gamepad | none | None (unreadable)
    value_s: int | None
    text: str | None  # "M:SS"
    score: float  # lowest digit NCC


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32).ravel() - a.mean()
    b = b.astype(np.float32).ravel() - b.mean()
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / d) if d > 0 else 0.0


def _resize(a: np.ndarray, wh: tuple[int, int]) -> np.ndarray:
    return np.asarray(Image.fromarray(a.astype(np.uint8)).resize(wh, Image.BILINEAR), np.float32)


def ink_mask(box: np.ndarray) -> np.ndarray:
    """Dark ink relative to the box background (works on white and on slightly grey boxes)."""
    bg = np.percentile(box, 90)
    return box < bg - 60


def digit_runs(digits: np.ndarray) -> list[tuple[int, int]]:
    """Column runs of ink (x0, x1) in the digit area."""
    ink = ink_mask(digits)
    cols = ink.sum(axis=0) > 1
    runs, x = [], 0
    while x < len(cols):
        if cols[x]:
            x0 = x
            while x < len(cols) and cols[x]:
                x += 1
            runs.append((x0, x))
        x += 1
    # runs touching the crop edge are the neighbouring score panels, not text
    return [r for r in runs if r[0] > 0 and r[1] < len(cols)]


def glyph(digits: np.ndarray, run: tuple[int, int]) -> np.ndarray:
    """Tight crop of one run, as an ink image normalised to GLYPH."""
    ink = ink_mask(digits[:, run[0]:run[1]]).astype(np.uint8) * 255
    rows = np.nonzero(ink.any(axis=1))[0]
    if len(rows) == 0:
        return np.zeros(GLYPH[::-1], np.float32)
    return _resize(ink[rows[0]:rows[-1] + 1], GLYPH)


class ClockReader:
    def __init__(self, glyphs: Path | None = GLYPHS):
        self.digits: dict[int, np.ndarray] = {}
        self.icons: dict[str, np.ndarray] = {}
        if glyphs is not None and Path(glyphs).exists():
            g = np.load(glyphs)
            self.digits = {int(k[1:]): g[k] for k in g.files if k.startswith("d")}
            self.icons = {k[2:]: g[k] for k in g.files if k.startswith("i_")}

    def split(self, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(icon area, digit area) from the ink row blocks: digits = tallest block, icon = block above."""
        ink = ink_mask(box)
        ink[:, ink.mean(axis=0) > 0.6] = False  # columns dark on most rows are panel edges
        frac = ink.mean(axis=1)
        rows = (ink.sum(axis=1) > 1) & (frac < 0.8)  # full-width dark strips are bar edges, not text
        blocks, y = [], 0
        while y < len(rows):
            if rows[y]:
                y0 = y
                while y < len(rows) and rows[y]:
                    y += 1
                blocks.append((y0, y))
            y += 1
        if not blocks:
            return box[:0], box
        d = max(blocks, key=lambda b: b[1] - b[0])
        above = [b for b in blocks if b[1] <= d[0]]
        icon = box[above[-1][0]:above[-1][1]] if above else box[:0]
        return icon, box[d[0]:d[1]]

    def icon_of(self, icon_area: np.ndarray) -> tuple[str | None, float]:
        if icon_area.shape[0] < 8:  # no ink block above the digits
            return "none", 1.0
        ink = ink_mask(icon_area)
        img = _resize(ink.astype(np.uint8) * 255, ICON)
        scores = {k: _ncc(img, t) for k, t in self.icons.items()}
        if not scores:
            return None, 0.0
        best = max(scores, key=scores.get)
        return (best if scores[best] >= ICON_MIN_NCC else None), scores[best]

    def digit(self, g: np.ndarray, min_ncc: float = MIN_NCC, margin: float = MIN_MARGIN) -> int | None:
        """One normalised glyph -> digit, or None below min_ncc / without a clear margin."""
        sc = sorted(((_ncc(g, t), d) for d, t in self.digits.items()), reverse=True)
        if not sc or sc[0][0] < min_ncc or (len(sc) > 1 and sc[0][0] - sc[1][0] < margin):
            return None
        return sc[0][1]

    def read_box(self, box: np.ndarray) -> ClockRead:
        icon_area, digits = self.split(box)
        icon, _ = self.icon_of(icon_area)
        runs = [r for r in digit_runs(digits) if r[1] - r[0] >= 2]
        if len(runs) != 4:
            return ClockRead(icon, None, None, 0.0)
        widths = [r[1] - r[0] for r in runs]
        if int(np.argmin(widths)) != 1:  # colon must be the narrow second run
            return ClockRead(icon, None, None, 0.0)
        vals, worst = [], 1.0
        for r in (runs[0], runs[2], runs[3]):
            g = glyph(digits, r)
            sc = sorted(((_ncc(g, t), d) for d, t in self.digits.items()), reverse=True)
            if not sc or sc[0][0] < MIN_NCC or (len(sc) > 1 and sc[0][0] - sc[1][0] < MIN_MARGIN):
                return ClockRead(icon, None, None, sc[0][0] if sc else 0.0)
            vals.append(sc[0][1])
            worst = min(worst, sc[0][0])
        m, s1, s2 = vals
        if s1 > 5:
            return ClockRead(icon, None, None, worst)
        return ClockRead(icon, m * 60 + s1 * 10 + s2, f"{m}:{s1}{s2}", worst)
