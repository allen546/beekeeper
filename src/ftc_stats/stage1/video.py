"""The one way Stage 1 decodes raw video: ffmpeg to raw frames with exact source PTS.

Runs ffmpeg locally (on the Pi, where the raw store is) or over ssh when FTC_SSH is set (from the Mac).
All frames are scaled to the analysis canvas (1280 x 720) unless size is given, so overlay
coordinates in data/overlay/*.json are resolution independent.

MPEG-TS caveat (measured 2026-11-30, docs/measurements): with -copyts, `-ss` on .ts lands on the next
keyframe after (ss + start_time), up to one GOP (8.3 s on CNHAQ1) late, without an error. So windows
are decoded from SEEK_MARGIN earlier and trimmed by real PTS, and a window whose start is not reached
raises an error instead of returning shifted frames.
"""
from __future__ import annotations

import json

import os
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CANVAS = (1280, 720)
SEEK_MARGIN = 10.0
_DECODE_ERR_RE = re.compile(r"error while decoding|concealing|corrupt|non-existing PPS|Invalid NAL|missing picture", re.I)
_PTS_RE = re.compile(r"n:\s*\d+.*?pts_time:\s*([-\d.]+)")


def raw_root() -> str:
    return os.environ.get("FTC_RAW_ROOT", "/mnt/ftc-store/store/raw")


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    host = os.environ.get("FTC_SSH")
    if host:
        return subprocess.run(["ssh", host, shlex.join(cmd)], capture_output=True)
    return subprocess.run(cmd, capture_output=True)


@dataclass
class Probe:
    duration_s: float
    start_time_s: float  # container start (earliest stream; audio may start before video)
    width: int
    height: int
    fps: float
    codec: str
    video_start_s: float  # PTS of the first video frame; clip times are video PTS


def probe(rel: str, root: str | None = None) -> Probe:
    path = f"{root or raw_root()}/{rel}"
    p = _run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
              "stream=codec_name,width,height,avg_frame_rate,start_time:format=duration,start_time",
              "-of", "json", path])
    if p.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {rel}: {p.stderr.decode(errors='replace')[-300:]}")
    d = json.loads(p.stdout.decode())
    st, fm = d["streams"][0], d["format"]
    num, _, den = st["avg_frame_rate"].partition("/")
    start = float(fm.get("start_time", 0) or 0)
    return Probe(float(fm["duration"]), start, int(st["width"]), int(st["height"]),
                 float(num) / float(den or 1), st["codec_name"], float(st.get("start_time", start) or start))


def decode(rel: str, *, ss: float | None = None, t: float | None = None, keyframes_only: bool = False,
           crop: tuple[int, int, int, int] | None = None, size: tuple[int, int] = CANVAS,
           gray: bool = False, errors: list[str] | None = None,
           with_field: tuple[int, int] | None = None, root: str | None = None,
           seek_margin: float = SEEK_MARGIN) -> tuple[np.ndarray, np.ndarray]:
    """Decode frames of a raw file. If `errors` is a list, decoder error lines are appended to it. Returns (frames [n,h,w(,3)] uint8, pts_s [n]) in source time.

    ss/t: window in source PTS (seconds). crop: (w, h, x, y) on the scaled canvas, applied after scaling.
    root: folder holding `rel` (default: FTC_RAW_ROOT).
    seek_margin: decode from this far before ss (SEEK_MARGIN for .ts; less for mp4 cut clips).
    """
    path = f"{root or raw_root()}/{rel}"
    pre: list[str] = ["-skip_frame", "nokey"] if keyframes_only else []
    win: list[str] = []
    if ss is not None:
        win += ["-ss", f"{max(ss - seek_margin, 0.0):.3f}"]
    if t is not None:
        win += ["-t", f"{t + (seek_margin if ss is not None else 0.0):.3f}"]
    vf = []
    if ss is not None:
        # drop the seek margin inside ffmpeg (with -copyts, t is source PTS), before scaling and transfer
        end = f"{ss + t:.4f}" if t is not None else "1e12"
        vf.append(f"select='between(t\\,{ss - 1e-4:.4f}\\,{end})'")
    vf.append(f"scale={size[0]}:{size[1]}")
    w, h = size
    if crop is not None and with_field is not None:
        # one decode, two views stacked: the crop on top, the whole frame scaled to with_field below
        cw, ch, cx, cy = crop
        fw, fh = with_field
        assert fw == cw, "with_field width must equal the crop width"
        vf.append(f"split[a][b];[a]crop={cw}:{ch}:{cx}:{cy}[c];[b]scale={fw}:{fh}[f];[c][f]vstack")
        w, h = cw, ch + fh
    elif crop is not None:
        cw, ch, cx, cy = crop
        vf.append(f"crop={cw}:{ch}:{cx}:{cy}")
        w, h = cw, ch
    vf.append("showinfo")
    pix = "gray" if gray else "rgb24"
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-v", "info", *pre, "-copyts", *win, "-i", path, "-an",
           "-vf", ",".join(vf), "-fps_mode", "passthrough", "-pix_fmt", pix, "-f", "rawvideo", "-"]
    p = _run(cmd)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {rel}: {p.stderr.decode(errors='replace')[-500:]}")
    ch_n = 1 if gray else 3
    frames = np.frombuffer(p.stdout, np.uint8)
    n = frames.size // (w * h * ch_n)
    frames = frames[: n * w * h * ch_n].reshape((n, h, w) if gray else (n, h, w, 3))
    err_text = p.stderr.decode(errors="replace")
    pts = np.array([float(m) for m in _PTS_RE.findall(err_text)])
    if errors is not None:
        errors += [l for l in err_text.splitlines() if _DECODE_ERR_RE.search(l)]
    if len(pts) != n:
        raise RuntimeError(f"{rel}: {n} frames but {len(pts)} pts lines (crop sizes must be even)")
    if ss is not None:
        end = ss + t if t is not None else np.inf
        keep = (pts >= ss - 1e-6) & (pts < end)
        frames, pts = frames[keep], pts[keep]
        gap = keyframes_only and 9.0 or 0.1  # keyframe scans start at the first keyframe after ss
        if len(pts) == 0 or pts[0] > ss + gap:
            raise RuntimeError(f"{rel}: window start {ss} not reached (first pts {pts[0] if len(pts) else None})")
    return frames, pts


def packet_times(rel: str, root: str | None = None) -> np.ndarray:
    """Sorted PTS (s) of every video packet, read from the container without decoding."""
    path = f"{root or raw_root()}/{rel}"
    p = _run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
              "-of", "csv=p=0", path])
    if p.returncode != 0:
        raise RuntimeError(f"ffprobe packets failed for {rel}: {p.stderr.decode(errors='replace')[-300:]}")
    vals = [l.strip().rstrip(",") for l in p.stdout.decode().splitlines()]
    return np.sort(np.array([float(v) for v in vals if v and v != "N/A"]))


def frames_at(rel: str, times: list[float], **kw) -> tuple[np.ndarray, np.ndarray]:
    """One frame at (or just after) each time, decoded with a short window each."""
    out, pts = [], []
    for tt in times:
        f, p = decode(rel, ss=tt, t=0.2, **kw)
        out.append(f[0])
        pts.append(p[0])
    return np.stack(out), np.array(pts)


def file_list(event: str) -> list[str]:
    """Video files of an event, relative to the raw root, sorted. Skips in-progress .part folders."""
    root = f"{raw_root()}/{event}"
    cmd = ["find", root, "-type", "d", "-name", ".part", "-prune", "-o", "-type", "f", "(",
           "-iname", "*.mp4", "-o", "-iname", "*.ts", "-o", "-iname", "*.webm", "-o", "-iname", "*.mkv", ")",
           "-print"]
    p = _run(cmd)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode(errors="replace"))
    rels = [str(Path(line).relative_to(raw_root())) for line in p.stdout.decode().splitlines() if line]
    return sorted(rels)
