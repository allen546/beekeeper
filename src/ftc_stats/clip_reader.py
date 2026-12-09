"""Shared streaming clip reader for Stages 2–5.

Decodes match clips via streaming ffmpeg with exact video packet PTS (handles VFR Douyu MP4s,
MPEG-TS, non-zero start_time offsets, and AV1 without adding PyAV as a dependency).

All caller times (`t_start`, `t_end`, `FrameSample.match_t_s`) are in match time where
`match_t_s == 0.0` is match start (`clip_pts_s == match_start_s`).
"""
from __future__ import annotations

import json
import queue
import re
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

_PTS_RE = re.compile(r"n:\s*\d+.*?pts_time:\s*([-\d.]+)")
_EOF = object()


@dataclass(frozen=True)
class ClipInfo:
    width: int
    height: int
    fps: float
    duration_s: float
    video_start_s: float
    codec: str


@dataclass(frozen=True)
class FrameSample:
    bgr: np.ndarray  # (H, W, 3) uint8 BGR
    match_t_s: float  # clip_pts_s - match_start_s
    clip_pts_s: float  # exact container video PTS (s)


def probe_clip(clip_path: str | Path) -> ClipInfo:
    path = Path(clip_path)
    if not path.exists():
        raise FileNotFoundError(path)
    p = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,width,height,avg_frame_rate,start_time:format=duration,start_time",
            "-of", "json", str(path),
        ],
        capture_output=True,
    )
    if p.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {p.stderr.decode(errors='replace')[-300:]}")
    d = json.loads(p.stdout.decode())
    st, fm = d["streams"][0], d["format"]
    num, _, den = st["avg_frame_rate"].partition("/")
    fmt_start = float(fm.get("start_time") or 0.0)
    vid_start = float(st.get("start_time") if st.get("start_time") is not None else fmt_start)
    return ClipInfo(
        width=int(st["width"]),
        height=int(st["height"]),
        fps=float(num) / float(den or 1.0),
        duration_s=float(fm["duration"]),
        video_start_s=vid_start,
        codec=st["codec_name"],
    )


def load_manifest(manifest_path: str | Path) -> dict[str, dict]:
    """Load canonical manifest.jsonl into {match_id: record}, skipping superseded rows."""
    out: dict[str, dict] = {}
    for line in Path(manifest_path).read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("superseded_by"):
            continue
        mid = rec.get("match_id")
        if mid:
            out[mid] = rec
    return out


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            break
        buf += chunk
    return bytes(buf)


def iter_frames(
    clip_path: str | Path,
    match_start_s: float,
    *,
    t_start: float = 0.0,
    t_end: float | None = 160.5,
    fps: float | None = None,
    size: tuple[int, int] | None = (1280, 720),
    crop: tuple[int, int, int, int] | None = None,
    keyframes_only: bool = False,
    seek_margin_s: float = 10.0,
) -> Iterator[FrameSample]:
    """Stream BGR frames from `clip_path` over match window `[t_start, t_end]`.

    - `size`: `(width, height)` canvas before cropping, or `None` for native resolution.
    - `crop`: `(x0, y0, x1, y1)` pixel box in `size` coordinates (open-ended `[y0:y1, x0:x1]`).
    - `fps`: minimum step `1 / fps` by real source PTS (never duplicates/synthesizes frames).
    """
    if fps is not None and fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if t_end is not None and t_end < t_start:
        raise ValueError(f"t_end ({t_end}) < t_start ({t_start})")

    info = probe_clip(clip_path)
    base_w, base_h = (info.width, info.height) if size is None else size
    out_w, out_h = base_w, base_h
    if crop is not None:
        x0, y0, x1, y1 = crop
        if not (0 <= x0 < x1 <= base_w and 0 <= y0 < y1 <= base_h):
            raise ValueError(f"crop {crop} outside frame size {(base_w, base_h)}")
        out_w, out_h = x1 - x0, y1 - y0

    pts0 = match_start_s + t_start
    pts1 = None if t_end is None else (match_start_s + t_end)

    # -ss before -i is relative to container start_time (audit E1); subtract video_start_s + margin.
    rel_seek = max(0.0, (pts0 - info.video_start_s) - seek_margin_s)
    pre: list[str] = ["-skip_frame", "nokey"] if keyframes_only else []
    seek_args: list[str] = ["-ss", f"{rel_seek:.3f}"] if rel_seek > 0 else []
    if pts1 is not None:
        # Upper-bound ffmpeg duration generously so we stop decoding promptly after pts1.
        dur = max(0.5, (pts1 - (info.video_start_s + rel_seek)) + 2.0)
        seek_args += ["-t", f"{dur:.3f}"]

    end_expr = f"{pts1 + 1e-4:.4f}" if pts1 is not None else "1e12"
    sel = f"between(t\\,{pts0 - 1e-4:.4f}\\,{end_expr})"
    if fps is not None:
        step = 1.0 / fps - 1e-4
        sel = f"{sel}*(isnan(prev_selected_t)+gte(t-prev_selected_t\\,{step:.6f}))"

    vf = [f"select='{sel}'"]
    if size is not None and (base_w, base_h) != (info.width, info.height):
        vf.append(f"scale={base_w}:{base_h}")
    if crop is not None:
        x0, y0, x1, y1 = crop
        # Convert to bgr24 before cropping so odd x0/y0/w/h never snap to yuv420p chroma grid.
        vf.append("format=bgr24")
        vf.append(f"crop={out_w}:{out_h}:{x0}:{y0}")
    vf.append("showinfo")

    cmd = [
        "ffmpeg", "-hide_banner", "-nostdin", "-v", "info",
        *pre, "-copyts", *seek_args, "-i", str(clip_path), "-an",
        "-vf", ",".join(vf), "-fps_mode", "passthrough",
        "-pix_fmt", "bgr24", "-f", "rawvideo", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None and proc.stderr is not None

    pts_q: queue.Queue = queue.Queue()
    err_tail: list[str] = []

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        for raw in proc.stderr:
            line = raw.decode(errors="replace")
            m = _PTS_RE.search(line)
            if m:
                pts_q.put(float(m.group(1)))
            else:
                err_tail.append(line)
                if len(err_tail) > 40:
                    del err_tail[0]
        pts_q.put(_EOF)

    reader_t = threading.Thread(target=_drain_stderr, daemon=True)
    reader_t.start()

    frame_bytes = out_w * out_h * 3
    closed_early = False
    try:
        while True:
            raw = _read_exact(proc.stdout, frame_bytes)
            if not raw:
                break
            if len(raw) != frame_bytes:
                raise RuntimeError(f"Truncated frame from {clip_path}: got {len(raw)} of {frame_bytes} bytes")
            pts = pts_q.get()
            if pts is _EOF:
                raise RuntimeError(f"PTS stream ended before frame stream for {clip_path}")
            if pts < pts0 - 1e-4:
                continue
            if pts1 is not None and pts > pts1 + 1e-4:
                break
            bgr = np.frombuffer(raw, np.uint8).reshape((out_h, out_w, 3)).copy()
            yield FrameSample(bgr=bgr, match_t_s=pts - match_start_s, clip_pts_s=pts)
    except GeneratorExit:
        closed_early = True
        raise
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        proc.stdout.close()
        reader_t.join(timeout=3.0)
        proc.stderr.close()
        if not closed_early and proc.returncode not in (0, None, -15):
            raise RuntimeError(f"ffmpeg failed ({proc.returncode}) for {clip_path}: {''.join(err_tail[-10:])}")


def iter_match_frames(
    match_id: str,
    manifest_path: str | Path,
    clips_root: str | Path,
    **kwargs,
) -> Iterator[FrameSample]:
    """Look up `match_id` in `manifest.jsonl` and stream frames via `iter_frames`."""
    rec = load_manifest(manifest_path)[match_id]
    clip = rec.get("clip") or {}
    rel = clip.get("rel_path")
    start = clip.get("match_start_s")
    if not rel or start is None:
        raise ValueError(f"{match_id} has incomplete clip metadata: rel_path={rel!r}, match_start_s={start!r}")
    return iter_frames(Path(clips_root) / rel, float(start), **kwargs)
