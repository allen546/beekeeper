"""ms per read of each overlay item on real frames (isolated: frames decoded first, no decoder running).

  uv run python scripts/overlay_cost.py TS.ts [START_PTS] [N_FRAMES]
Prints JSON: median and p95 ms per read for find_clock_box (full frame), bar_at, clock, header, teams, tips, and the
whole OverlayReader.feed per frame (one match phase). Doc: docs/measurements/2026-12-08-overlay-live-cost.md.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from beekeeper.frames import FrameSource
from beekeeper.overlay_live import OverlayReader, _gray
from ftc_stats.stage1 import header as hdr
from ftc_stats.stage1 import locate, overlay_id, tip_counter


def main(argv: list[str]) -> int:
    ts, t0, n = argv[1], float(argv[2]) if len(argv) > 2 else 340.0, int(argv[3]) if len(argv) > 3 else 150
    frames = [f for f, _ in zip(FrameSource(ts, lambda: True, fps=12.5, start_pts=t0, end_pts=t0 + n / 12.5 + 1), range(n))]
    rd = OverlayReader()
    b = locate.find_clock_box(np.ascontiguousarray(frames[0].bgr[..., ::-1]))
    st, x_in = locate.strip(b)
    y0, y1 = hdr.header_rows(b.y)
    bb = locate.Box(b.w, b.h, b.x, b.y - y0)
    tb = locate.Box(b.w, b.h, b.x, 0)

    def strip(f): return np.ascontiguousarray(f.bgr[st.y:st.y + st.h, st.x:st.x + st.w, ::-1])
    def band(f): return np.ascontiguousarray(f.bgr[y0:b.y + b.h, :, ::-1])
    items = {
        "find_clock_box (full frame, incl. BGR->RGB)": lambda f: locate.find_clock_box(np.ascontiguousarray(f.bgr[..., ::-1])),
        "bar_at (incl. strip crop)": lambda f: locate.bar_at(strip(f), b, x_in),
        "clock read_box (incl. strip crop, gray)": lambda f: rd.clock_reader.read_box(_gray(strip(f)[:, x_in:x_in + b.w])),
        "header read (incl. band crop)": lambda f: rd.header_reader.read(band(f)[:y1 - y0]),
        "teams read_bar (incl. band crop)": lambda f: overlay_id.read_bar(band(f), bb, rd.clock_reader),
        "tips read_tips (incl. band crop)": lambda f: tip_counter.read_tips(band(f)[y1 - y0:], tb, rd.clock_reader),
    }
    out = {"ts": ts, "start_pts": t0, "frames": len(frames), "box": b.__dict__}
    for name, fn in items.items():
        ms = []
        for f in frames[: (20 if "find" in name else len(frames))]:
            t = time.perf_counter()
            fn(f)
            ms.append(1000 * (time.perf_counter() - t))
        out[name] = {"median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)), "n": len(ms)}
    ms = []
    for k, f in enumerate(frames):
        t = time.perf_counter()
        rd.feed(f)
        ms.append(1000 * (time.perf_counter() - t))
    out["OverlayReader.feed per frame (calibration frames included)"] = {"median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)), "n": len(ms)}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
