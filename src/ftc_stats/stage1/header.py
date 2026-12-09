"""Read the match header: the black strip right above the score bar (FTC Live overlay).

Its right half names the match: "Qualification 12 of 36", "Practice 3 of 6", "Playoff Match 3"
(seen 2026-11-30 at CNSHQ1, CNHAQ1, AUWAQ, CAONNYQ, USCALAESS2/3; work/header/montage.png). The strip
sits directly above the clock box at every venue (bar on top or at the bottom), HEADER_H canvas px high.

Reading (white text on black, 1280x720 canvas):
  ink    : grey > INK_GREY and low saturation, in columns TEXT_X, rows of the dark header background.
  tokens : column runs of ink; a gap >= WORD_GAP px starts a new token. Adjacent number tokens merge
           (a narrow '1' leaves a wide gap: '14' splits into '1' '4').
  words  : a token matched by NCC against word templates (Qualification, Practice, Playoff, Match, of).
  digits : each run of a non-word token against header digit templates (ClockReader.digit).
Templates are data: data/overlay/header_glyphs.npz (scripts/overlay/build_header_glyphs.py, train
events from data/splits.json). Anything that does not parse into a known form returns kind None with
the token text: never a guess.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .clock import ClockReader, _ncc, _resize, glyph

GLYPHS = Path("data/overlay/header_glyphs.npz")
HEADER_H = 50
TEXT_X = (650, 1040)
INK_GREY = 150
LOW_SAT = 60
BG_DARK = 70
WORD_GAP = 5
NUM_GAP = 12
WORD = (96, 24)
# Header digits are ~20 px high; a narrow '1' (7-8 px) stretched to the 16 px template scores 0.70-0.72
# and USCALAESS3's '8' 0.78-0.79, with the runner-up >= 0.17 lower (2026-11-30, build_header_glyphs
# test). So a lower floor with a wide margin. Chosen on USCALAESS2/3 strips: those are no longer
# held out for this reader.
DIGIT_MIN_NCC = 0.65
DIGIT_MARGIN = 0.15
WORD_MIN_NCC = 0.80
WORD_MARGIN = 0.05
FORMS = {("Qualification", "#", "of", "#"): "Q", ("Practice", "#", "of", "#"): "P", ("Playoff", "Match", "#"): "S"}


@dataclass(frozen=True)
class HeaderRead:
    kind: str | None  # "Q" | "P" | "S" | None (unreadable or unknown form)
    number: int | None
    of: int | None
    text: str  # tokens as read, '?' for an unknown token


def header_rows(box_y: int) -> tuple[int, int]:
    return max(box_y - HEADER_H, 0), box_y


def text_ink(strip: np.ndarray) -> np.ndarray:
    """Bool ink of the header text (rows trimmed to the text), columns TEXT_X of a full-width strip."""
    a = strip[:, TEXT_X[0]:TEXT_X[1]].astype(np.int16)
    g, sat = a.mean(2), a.max(2) - a.min(2)
    dark = np.median(g, axis=1) < BG_DARK  # header rows (field rows above or below are brighter)
    ink = (g > INK_GREY) & (sat < LOW_SAT) & dark[:, None]
    rows = np.nonzero(ink.sum(1) > 2)[0]
    return ink[rows[0]:rows[-1] + 1] if len(rows) else ink[:0]


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    out, x = [], 0
    while x < len(mask):
        if mask[x]:
            x0 = x
            while x < len(mask) and mask[x]:
                x += 1
            out.append((x0, x))
        x += 1
    return out


def tokens(ink: np.ndarray) -> list[list[tuple[int, int]]]:
    cols = _runs(ink.sum(0) > 0)
    out: list[list[tuple[int, int]]] = []
    for r in cols:
        if out and r[0] - out[-1][-1][1] < WORD_GAP:
            out[-1].append(r)
        else:
            out.append([r])
    return out


def word_image(ink: np.ndarray, tok: list[tuple[int, int]]) -> np.ndarray:
    w = ink[:, tok[0][0]:tok[-1][1]].astype(np.uint8) * 255
    rows = np.nonzero(w.any(1))[0]
    return _resize(w[rows[0]:rows[-1] + 1], WORD) if len(rows) else np.zeros(WORD[::-1], np.float32)


class HeaderReader:
    def __init__(self, glyphs: Path | None = GLYPHS):
        self.digits = ClockReader(glyphs=None)
        self.words: dict[str, np.ndarray] = {}
        if glyphs is not None and Path(glyphs).exists():
            g = np.load(glyphs)
            self.digits.digits = {int(k[1:]): g[k] for k in g.files if k.startswith("d")}
            self.words = {k[2:]: g[k] for k in g.files if k.startswith("w_")}

    def word(self, img: np.ndarray) -> str | None:
        sc = sorted(((_ncc(img, t), w) for w, t in self.words.items()), reverse=True)
        if not sc or sc[0][0] < WORD_MIN_NCC or (len(sc) > 1 and sc[0][0] - sc[1][0] < WORD_MARGIN):
            return None
        return sc[0][1]

    def read(self, strip: np.ndarray) -> HeaderRead:
        """strip: full-width RGB rows header_rows(box.y) of the 1280x720 canvas."""
        ink = text_ink(strip)
        if ink.shape[0] < 6:
            return HeaderRead(None, None, None, "")
        band = np.where(ink, 0, 255).astype(np.uint8)
        parts: list[tuple[str, tuple[int, int]]] = []  # (text, x-extent); '#'-numbers keep digits
        for tok in tokens(ink):
            w = self.word(word_image(ink, tok))
            if w is not None:
                parts.append((w, (tok[0][0], tok[-1][1])))
                continue
            ds = [self.digits.digit(glyph(band, r), DIGIT_MIN_NCC, DIGIT_MARGIN) for r in tok]
            txt = "".join(str(d) for d in ds) if all(d is not None for d in ds) else "?"
            if txt != "?" and parts and parts[-1][0].isdigit() and tok[0][0] - parts[-1][1][1] <= NUM_GAP:
                parts[-1] = (parts[-1][0] + txt, (parts[-1][1][0], tok[-1][1]))
            else:
                parts.append((txt, (tok[0][0], tok[-1][1])))
        texts = [p[0] for p in parts]
        form = tuple("#" if t.isdigit() else t for t in texts)
        # "of M" is not part of the ID: an unread M (USCALAESS3 '8' in "of 18") keeps the read
        if len(form) >= 4 and form[2] == "of" and all(x in ("#", "?") for x in form[3:]):
            m = "".join(texts[3:])
            form = form[:3] + ("#",)
            texts = texts[:3] + [m if m.isdigit() else "?"]
        kind = FORMS.get(form)
        if kind is None:
            return HeaderRead(None, None, None, " ".join(texts))
        nums = [int(t) if t.isdigit() else None for t in texts if t.isdigit() or t == "?"]
        return HeaderRead(kind, nums[0], nums[1] if len(nums) > 1 else None, " ".join(texts))
