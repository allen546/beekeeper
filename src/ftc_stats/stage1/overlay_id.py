"""Read match identity from the FTC Live match bar: the 4 team numbers and the AUTO score.

Layout facts (seen on CNHAQ1 Q3, 2026-11-30; positions are found, not preset): left of the red score
panel is a white box with the two red team numbers stacked; right of the blue panel the same for blue.
Team logos sit beside the numbers (coloured, so excluded from ink). During the 8 s AUTO->TELEOP
transition the panels show the AUTO score, which equalled FTCScout autoPoints on CNHAQ1 Q3 (31-48).

Digits are read with the clock templates (same font; normalised size). A number is the longest run
of confidently read digits. A digit missed at an end or in the middle gives a contiguous fragment
('6424' for 16424), which the gate treats as no evidence; a digit misread as another gives a
different number, which the gate rejects.
"""
from __future__ import annotations

import numpy as np

from . import locate
from .clock import ClockReader, glyph

MIN_TEAM_BOX_W = 40
LOW_SAT = 60


def _runs(mask1d: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.r_[0, mask1d.astype(np.int8), 0])
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


PANEL_FRAC = 0.2  # a panel column is mostly red/blue; its white score digits and label cover the rest
TEAM_FRAC = 0.3  # a team-box column is mostly white; digits and logos cover the rest
MAX_SEAM = 12  # px of border between a score panel and its team box


def _walk(frac: np.ndarray, x: int, step: int, min_frac: float) -> int:
    while 0 < x < len(frac) - 1 and frac[x] >= min_frac:
        x += step
    return x


def side_boxes(f: np.ndarray, b: locate.Box) -> dict:
    """x-ranges of the red/blue score panels and team boxes, from per-column colour fractions over the
    bar's rows. (A single row fails where it crosses a big white score digit: USMISCM3-Q002, 2026-11-30.)
    A team box background is white, or yellow for a team carrying a yellow card (USMISCM3-Q016)."""
    rows = f[b.y:b.y + b.h].astype(np.int16)
    yellow = (rows[..., 0] > 195) & (rows[..., 1] > 180) & (rows[..., 2] < 120)  # a team carrying a yellow card
    red, blue, white = (m[b.y:b.y + b.h] for m in locate.masks(f))
    red, blue, white = red.mean(0), blue.mean(0), (white | yellow).mean(0)
    out = {}
    for name, panel, x, step in (("red", red, b.x - 3, -1), ("blue", blue, b.x + b.w + 3, 1)):
        p_end = _walk(panel, x, step, PANEL_FRAC)
        a = p_end
        while 0 < a < f.shape[1] - 1 and white[a] < TEAM_FRAC and abs(a - p_end) < MAX_SEAM:
            a += step
        t_end = _walk(white, a, step, TEAM_FRAC)
        out[f"{name}_panel"] = tuple(sorted((x, p_end)))
        out[f"{name}_team"] = tuple(sorted((a, t_end))) if abs(t_end - a) >= MIN_TEAM_BOX_W else None
    return out


def _blocks(rows: np.ndarray, min_h: int) -> list[tuple[int, int]]:
    return [(s, e) for s, e in _runs(rows) if e - s >= min_h]


def read_number(reader: ClockReader, ink: np.ndarray) -> str | None:
    """ink: bool image of one text line. Longest run of confident digits; logos at the ends only."""
    band = np.where(ink, 0, 255).astype(np.uint8)
    cols = [r for r in _runs(ink.sum(0) > 0) if r[1] - r[0] >= 2]
    reads = [reader.digit(glyph(band, r)) for r in cols]
    best, cur = [], []
    for k, d in enumerate(reads):
        if d is not None:
            cur.append(k)
            if len(cur) > len(best):
                best = list(cur)
        else:
            cur = []
    if not best:
        return None
    first, last = best[0], best[-1]
    # An unread run beside or inside the digits can be a logo or a digit we failed to read
    # (CAONNYQ-Q019: 16424 read as 6424; USMISCM3: a logo stroke read as '1'). Shape and gap do not
    # separate them (Q019 logo gap 7 px vs missed '1' gap 6 px), so the reader returns its longest
    # run of sure digits. That is the number or a contiguous piece of it, and the identity gate
    # counts a piece as no evidence (verify.check_identity); only exact reads admit a clip.
    return "".join(str(reads[k]) for k in range(first, last + 1))


def read_bar(f: np.ndarray, b: locate.Box, reader: ClockReader) -> dict:
    """{'red_teams': [..], 'blue_teams': [..], 'red_score', 'blue_score'}; None where unreadable."""
    sb = side_boxes(f, b)
    rows = f[b.y:b.y + b.h].astype(np.int16)
    g, sat = rows.mean(2), rows.max(2) - rows.min(2)
    out: dict = {}
    min_h = max(b.h // 12, 6)
    for side in ("red", "blue"):
        tb = sb[f"{side}_team"]
        teams = None
        if tb is not None:
            ink = (g[:, tb[0]:tb[1]] < 110) & (sat[:, tb[0]:tb[1]] < LOW_SAT)
            bl = sorted(_blocks(ink.sum(1) > 1, min_h), key=lambda s: s[1] - s[0], reverse=True)[:2]
            if len(bl) == 2:
                teams = [read_number(reader, ink[s:e]) for s, e in sorted(bl)]
                if any(t is None for t in teams):
                    teams = None
        out[f"{side}_teams"] = teams
        p = sb[f"{side}_panel"]
        ink = (g[:, p[0]:p[1]] > 200) & (sat[:, p[0]:p[1]] < LOW_SAT)
        bl = _blocks(ink.sum(1) > 1, min_h)
        score = None
        if bl:
            s, e = max(bl, key=lambda s: s[1] - s[0])  # score digits are the tallest text in the panel
            txt = read_number(reader, ink[s:e])
            score = int(txt) if txt else None
        out[f"{side}_score"] = score
    return out
