"""Decode speed of beekeeper.frames.FrameSource on a finished file: software vs videotoolbox, and pixel diff.

Usage: PYTHONPATH=src uv run --with numpy python scripts/bench_frames.py FILE.ts [--seconds 15]
Whole file each time. fps=None outputs every frame (limited by the BGR pipe, about 60-70 fps); fps=12.5 is the real use.
"""
import sys
import time

import numpy as np

from beekeeper.frames import FrameSource


def run(path, hw, fps, limit):
    t0 = time.time()
    fr = []
    for f in FrameSource(path, lambda: True, fps=fps, hwaccel=hw):
        fr.append(f)
    return fr, time.time() - t0


path = sys.argv[1]
for fps, limit in ((None, 0), (12.5, 0)):
    res = {}
    for hw in (None, "videotoolbox"):
        fr, dt = run(path, hw, fps, limit)
        res[hw] = fr
        span = fr[-1].pts - fr[0].pts
        print(f"{path} fps={fps} hw={hw}: {len(fr)} frames out in {dt:.2f}s wall (whole file, incl. startup and teardown); "
              f"out {len(fr)/dt:.1f} fps; source span {span:.2f}s = {span/dt:.1f}x real time")
    a, b = res[None], res["videotoolbox"]
    n = min(len(a), len(b))
    same_pts = [x.pts for x in a[:n]] == [x.pts for x in b[:n]]
    diffs = [int(np.abs(x.bgr.astype(np.int16) - y.bgr).max()) for x, y in zip(a[:n], b[:n])]
    print(f"  sw vs vt: n={n} same_pts={same_pts} max pixel diff max={max(diffs)} mean-of-max={np.mean(diffs):.1f} identical_frames={sum(d==0 for d in diffs)}")
