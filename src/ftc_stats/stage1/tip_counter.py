"""Read the HIVE TIP counter of each alliance from the FTC Live match bar.

Layout (seen 2026-12-02 on 24 frames, 8 events: AUWAQ-Q016, CAONNYQ-Q009, CNHAQ1-Q005, CNSHQ2-Q009,
USCALAESS2-Q004, USMIBEQ-Q028, USMITEQ-Q039, USWABAM1-Q015 at match t = 25, 100, 156 s; frames in
work/tipkey/samples, pulled from the Pi store clips): outward of each team-number box sits a hive
icon, then a small white box with the alliance's TIP count in black digits, then '/4' (below 4 TIPs),
'/7' (4-6 TIPs) or a check mark (7 or more). The count is not capped: CNSHQ2-Q011 shows 7, 9, 10
(work/tipcap_check/q011_stack.png). The box moves between AUTO (x ~ 82-123 / 1142-1183 on the 1280
canvas) and TELEOP (x ~ 155-196 / 1069-1110), so it is found by shape, not by position.

Shape, as fractions of the clock-box height b.h (measured on the 24 frames above):
  width 0.33-0.36, height of the white block 0.27-0.28, fill (white fraction inside) >= 0.82.
No other white block outside the clock box falls in the BOX_* ranges below on those frames.

Digits are read with the clock templates (overlay_id.read_number). Exactly one box per side, or the
side reads None with a reason: never a guess.
"""
from __future__ import annotations

import numpy as np

from . import locate, overlay_id
from .clock import ClockReader, glyph

COL_WHITE = 0.15   # a column belongs to a white block if >= 15 % of bar rows are white
MERGE_GAP = 0.2    # runs closer than 0.2 * b.h are one block (the digit splits the box's white columns)
ROW_WHITE = 0.5    # a row belongs to the block if >= 50 % of its edge columns are white
BOX_W = (0.28, 0.44)
BOX_H = (0.22, 0.34)
BOX_FILL = 0.70
INK_GREY = 110
LOW_SAT = 60


def white_blocks(f: np.ndarray, b: locate.Box) -> list[dict]:
    """White blocks in the bar rows: x-range, y-range (bar-relative) and shape fractions of b.h."""
    _, _, white = locate.masks(f)
    W = white[b.y:b.y + b.h]
    runs = [r for r in overlay_id._runs(W.mean(0) > COL_WHITE) if r[1] - r[0] >= 3]
    merged: list[tuple[int, int]] = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= MERGE_GAP * b.h:
            merged[-1] = (merged[-1][0], r[1])
        else:
            merged.append((int(r[0]), int(r[1])))
    out = []
    for x0, x1 in merged:
        # height from the block's edge columns: digits do not reach them (two digits '10' cover most
        # rows of the middle columns: CNSHQ2-Q011 end, measured h 0.19 by middle rows vs 0.27 by edges)
        e = max(2, (x1 - x0) // 8)
        edges = np.concatenate([W[:, x0:x0 + e], W[:, x1 - e:x1]], axis=1)
        rows = overlay_id._runs(edges.mean(1) > ROW_WHITE)
        if not rows:
            continue
        y0, y1 = max(rows, key=lambda s: s[1] - s[0])
        out.append({
            "x": (x0, x1), "y": (int(y0), int(y1)),
            "w": (x1 - x0) / b.h, "h": (y1 - y0) / b.h, "fill": float(W[y0:y1, x0:x1].mean()),
        })
    return out


def is_tip_box(blk: dict) -> bool:
    return BOX_W[0] <= blk["w"] <= BOX_W[1] and BOX_H[0] <= blk["h"] <= BOX_H[1] and blk["fill"] >= BOX_FILL


def read_tips(f: np.ndarray, b: locate.Box, reader: ClockReader) -> dict:
    """{'red': int|None, 'blue': int|None, 'red_reason', 'blue_reason'} for one RGB canvas frame."""
    blks = [k for k in white_blocks(f, b) if is_tip_box(k)]
    sides = {"red": [k for k in blks if k["x"][1] <= b.x], "blue": [k for k in blks if k["x"][0] >= b.x + b.w]}
    out: dict = {}
    for side, cands in sides.items():
        out[side], out[f"{side}_reason"] = None, None
        if len(cands) != 1:
            out[f"{side}_reason"] = f"{len(cands)}_boxes"
            continue
        k = cands[0]
        (x0, x1), (y0, y1) = k["x"], k["y"]
        box = f[b.y + y0:b.y + y1, x0:x1].astype(np.int16)
        g, sat = box.mean(2), box.max(2) - box.min(2)
        ink = (g < INK_GREY) & (sat < LOW_SAT)
        ink[:, :1] = False
        ink[:, -1:] = False
        rows = overlay_id._runs(ink.sum(1) > 0)
        if not rows:
            out[f"{side}_reason"] = "no_ink"
            continue
        r0, r1 = rows[0][0], rows[-1][1]
        out[side], out[f"{side}_reason"] = read_all_digits(reader, ink[r0:r1])
    return out


def read_all_digits(reader: ClockReader, ink: np.ndarray) -> tuple[int | None, str | None]:
    """Every ink column run must read as a digit. Unlike overlay_id.read_number (team boxes have
    logos, so it keeps the longest sure run), a TIP box has only digits: a run that does not read
    makes the count None, so a smudged '1' in '10' never reads as 0."""
    band = np.where(ink, 0, 255).astype(np.uint8)
    cols = [r for r in overlay_id._runs(ink.sum(0) > 0) if r[1] - r[0] >= 2]
    if not cols:
        return None, "no_ink"
    if len(cols) > 2:
        return None, f"{len(cols)}_ink_runs"
    reads = [reader.digit(glyph(band, r)) for r in cols]
    if any(d is None for d in reads):
        return None, "unread"
    return int("".join(str(d) for d in reads)), None
