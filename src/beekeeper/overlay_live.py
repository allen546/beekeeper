"""I3 live overlay reader: frames in, events out (JSON-able dicts).

One reader of the FTC Live match bar, built from the frozen `ftc_stats.stage1` functions (no new thresholds):
  calibrate : `locate.find_clock_box` on full frames about once per CAL_EVERY_S until `locate.calibrate`
              finds a box with MIN_SUPPORT agreeing frames; a bar missing for RECAL_S calibrates again.
  clock     : every selected frame: `locate.bar_at` + `ClockReader.read_box` on a strip around the clock box
              -> `clock_phase.MatchClock` (phases, match start with method and error bound, match end).
  TIP       : every TIP_EVERY-th selected frame while a match is on: `tip_counter.read_tips` on the bar rows
              -> `overlay_votes.TipTimeline` (one event per confirmed change).
  identity  : header (`HeaderReader`) and 4 team numbers (`overlay_id.read_bar`) every ID_EVERY_S from
              `identify.FIRST_E` after the start -> `overlay_votes.IdentityVoter`.
Read costs (ms per read, M1 Pro Mac) are in docs/measurements/2026-12-08-overlay-live-cost.md. Frames are BGR; the
frozen readers want RGB, so only the crops are converted.
After the match end the TIP reads go on for POST_S seconds, then `match_summary` closes the match.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from beekeeper.clock_phase import RANK, MatchClock
from beekeeper.overlay_votes import IdentityVoter, TipTimeline
from ftc_stats.stage1 import header as hdr
from ftc_stats.stage1 import identify, locate, overlay_id, tip_counter
from ftc_stats.stage1.clock import ClockReader

DATA = Path(__file__).resolve().parents[2] / "data" / "overlay"
CAL_EVERY_S = 1.0
RECAL_S = 5.0
TIP_EVERY = 1
ID_EVERY_S = 2.0
POST_S = 3.0  # TIP reads after 0:00 (the final count; lab golden strips show it at clock 0:02)


def _gray(a: np.ndarray) -> np.ndarray:  # same weights as the lab scan.gray, on an RGB strip
    return (a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114).astype(np.uint8)


class OverlayReader:
    def __init__(self, data_dir: Path = DATA, tip_every: int = TIP_EVERY, id_every_s: float = ID_EVERY_S):
        self.clock_reader = ClockReader(data_dir / "clock_glyphs.npz")
        self.header_reader = hdr.HeaderReader(data_dir / "header_glyphs.npz")
        if not self.clock_reader.digits or not self.header_reader.words:
            raise FileNotFoundError(f"glyph templates missing or empty in {data_dir}")
        self.tip_every, self.id_every_s = tip_every, id_every_s
        self.box: locate.Box | None = None
        self._cal_boxes: list = []
        self._cal_next = 0.0
        self.mc = MatchClock()
        self.n = 0
        self.feed_s = 0.0  # seconds spent inside feed(): the reader alone, decode excluded
        self._phase_seen: str | None = None
        self.cost: dict[str, list] = defaultdict(lambda: [0, 0.0])  # item -> [reads, seconds]
        self._reset_match()

    def _reset_match(self) -> None:
        self.tips, self.ident = TipTimeline(), IdentityVoter()
        self._id_next = 0.0
        self._summary_due: float | None = None
        self._summarized = False

    def _new_match(self, e: dict) -> bool:
        """The clock state machine started over: abort, 2:30 hold, or AUTO right after an end."""
        return e["type"] == "match_abort" or (e["type"] == "phase" and (e["phase"] == "pre" or (
            e["phase"] == "AUTO" and self._phase_seen == "end")))

    def _timed(self, item: str, fn, *a):
        t = time.perf_counter()
        r = fn(*a)
        c = self.cost[item]
        c[0] += 1
        c[1] += time.perf_counter() - t
        return r

    # ---- calibration ----
    def _calibrate(self, frame, out: list[dict]) -> None:
        if frame.pts < self._cal_next:
            return
        self._cal_next = frame.pts + CAL_EVERY_S
        rgb = np.ascontiguousarray(frame.bgr[..., ::-1])
        self._cal_boxes.append(self._timed("find_clock_box", locate.find_clock_box, rgb))
        cal = locate.calibrate(self._cal_boxes)
        if cal["status"] == "ok":
            b = cal["boxes"][0]
            self.box = locate.Box(b["w"], b["h"], b["x"], b["y"])
            out.append({"type": "calibrated", "pts": frame.pts, "wall_time": frame.wall_time, "box": b,
                        "sampled": cal["sampled"], "found": cal["found"], "other_boxes": cal["boxes"][1:]})
            self._cal_boxes = []
        elif len(self._cal_boxes) % 60 == 0:
            out.append({"type": "calibration_manual", "pts": frame.pts, "wall_time": frame.wall_time,
                        "status": "manual", "reason": cal.get("reason", "no_match_bar_found"), "sampled": cal["sampled"]})

    # ---- one frame ----
    def feed(self, frame) -> list[dict]:
        t = time.perf_counter()
        try:
            return self._feed(frame)
        finally:
            self.feed_s += time.perf_counter() - t

    def _feed(self, frame) -> list[dict]:
        out: list[dict] = []
        self.n += 1
        if self.box is None:
            self._calibrate(frame, out)
            if self.box is None:
                return out
        b = self.box
        st, x_in = locate.strip(b, frame.bgr.shape[1])
        strip = np.ascontiguousarray(frame.bgr[st.y:st.y + st.h, st.x:st.x + st.w, ::-1])
        bar = self._timed("bar_at", locate.bar_at, strip, b, x_in)
        read = self._timed("clock", self.clock_reader.read_box, _gray(strip[:, x_in:x_in + b.w])) if bar else None
        ev = self.mc.update(frame.pts, frame.wall_time, bar, read)
        if any(e["type"] == "bar" and not e["present"] for e in ev) and self.mc.phase not in RANK:
            self._cal_boxes, self._cal_next = [], frame.pts + RECAL_S  # layout may have changed: calibrate again
            self.box = None
        for e in ev:
            if self._new_match(e):
                out += self.finish(frame.pts, frame.wall_time)
                self._reset_match()
            self._phase_seen = e["phase"] if e["type"] == "phase" else self._phase_seen
            out.append(e)
        if bar:
            self._read_match(frame, out)
        return out

    def _read_match(self, frame, out: list[dict]) -> None:
        mc, b, pts = self.mc, self.box, frame.pts
        if mc.phase == "end" and self._summary_due is None and mc.end_pts is not None:
            self._summary_due = mc.end_pts + POST_S
        if (mc.phase not in RANK and mc.phase != "end") or self._summarized:
            return
        y0, y1 = hdr.header_rows(b.y)
        band = None
        if self.n % self.tip_every == 0:
            band = np.ascontiguousarray(frame.bgr[y0:b.y + b.h, :, ::-1])
            tb = locate.Box(b.w, b.h, b.x, 0)
            r = self._timed("tips", tip_counter.read_tips, band[y1 - y0:], tb, self.clock_reader)
            for side in ("red", "blue"):
                out += self.tips.update(side, r[side], r[f"{side}_reason"], pts, frame.wall_time)
        s = mc.start()
        if s is not None and not self.ident.done and mc.phase in RANK:
            e = pts - (s[0] + s[1]) / 2
            if e >= identify.FIRST_E and pts >= self._id_next:
                self._id_next = pts + self.id_every_s
                if band is None:
                    band = np.ascontiguousarray(frame.bgr[y0:b.y + b.h, :, ::-1])
                bb = locate.Box(b.w, b.h, b.x, b.y - y0)
                self.ident.add(self._timed("header", self.header_reader.read, band[:y1 - y0]),
                               self._timed("teams", overlay_id.read_bar, band, bb, self.clock_reader))
                ev = self.ident.decide(pts, frame.wall_time, final=e >= identify.LAST_E)
                if ev:
                    out.append(ev)
        if self._summary_due is not None and pts >= self._summary_due:
            out += self._close(pts, frame.wall_time)

    def _close(self, pts: float, wall: float) -> list[dict]:
        out = []
        if not self.ident.done:  # match ended before the vote could decide: manual with the reason, never a guess
            ev = self.ident.decide(pts, wall, final=True)
            out.append(ev)
        if not self._summarized:
            self._summarized = True
            s = self.mc.start()
            out.append({"type": "match_summary", "pts": pts, "wall_time": wall, "tips": dict(self.tips.value),
                        "tip_changes": len(self.tips.changes), "start_pts": (s[0] + s[1]) / 2 if s else None,
                        "start_err_s": (s[1] - s[0]) / 2 if s else None, "start_method": s[2] if s else None,
                        "end_pts": self.mc.end_pts, "start_conflict": self.mc.conflict})
        return out

    def finish(self, pts: float, wall: float) -> list[dict]:
        """Stream ended: close a match that is waiting for its summary."""
        return self._close(pts, wall) if self._summary_due is not None and not self._summarized else []

    def cost_ms(self) -> dict[str, dict]:
        return {k: {"reads": n, "ms_per_read": 1000 * s / n if n else None} for k, (n, s) in self.cost.items()}


def run(frames: Iterable, reader: OverlayReader | None = None) -> Iterator[dict]:
    """Thin driver: events for every frame of a `FrameSource` (or any iterable of Frame)."""
    reader = reader or OverlayReader()
    last = None
    for f in frames:
        last = f
        yield from reader.feed(f)
    if last is not None:
        yield from reader.finish(last.pts, last.wall_time)


def main(argv: list[str] | None = None) -> int:
    from beekeeper.frames import FrameSource

    ap = argparse.ArgumentParser(description="Read the overlay of a finished .ts file; events as JSON lines")
    ap.add_argument("ts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=12.5)
    a = ap.parse_args(argv)
    reader = OverlayReader()
    t0 = time.perf_counter()
    with open(a.out, "w") as fh:
        src = FrameSource(a.ts, lambda: True, fps=a.fps)
        for ev in run(src, reader):
            fh.write(json.dumps(ev) + "\n")
    wall = time.perf_counter() - t0
    print(json.dumps({"frames": reader.n, "wall_s": wall, "feed_s": reader.feed_s, "reader_fps": reader.n / reader.feed_s, "cost_ms": reader.cost_ms()}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
