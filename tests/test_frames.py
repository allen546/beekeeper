"""Tests for beekeeper.frames (I2). Real-video tests read ~/Desktop/beekeeper-data/frames_test/ and skip if absent."""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from beekeeper import frames
from beekeeper.frames import FrameSource, FrameSourceError, StalledError
from ftc_stats.clip_reader import iter_frames

DATA = Path(os.environ.get("BEEKEEPER_FRAMES_TEST", Path.home() / "Desktop/beekeeper-data/frames_test"))
REAL = DATA / "hz_25s.ts"
_need_real = pytest.mark.skipif(not REAL.exists(), reason=f"real test clip {REAL} absent (cut from Hangzhou CNHAQ1 on the Pi)")


def need_real(f):
    """Real video or models: skip when the data is absent, and mark slow (run with -m slow)."""
    return pytest.mark.slow(_need_real(f))


@pytest.fixture(scope="module")
def synth(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("synth") / "synth.ts"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30:duration=3",
                    "-c:v", "libx264", "-g", "15", "-bf", "2", "-output_ts_offset", "5.5", "-f", "mpegts", str(p)], check=True)
    return p


def info(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=start_time",
                          "-of", "json", str(path)], capture_output=True, check=True).stdout
    return json.loads(out)["streams"][0]


def compare(path: Path, fps: float, ref_fps: float, t0: float, t1: float | None):
    """Return (n_src, n_ref, max pts diff, max pixel diff). Raises AssertionError on any mismatch."""
    ref = list(iter_frames(path, 0.0, t_start=t0, t_end=t1, fps=ref_fps, size=(1280, 720)))
    got = list(FrameSource(path, lambda: True, fps=fps, start_pts=t0, end_pts=t1))
    assert len(got) == len(ref), f"frame count {len(got)} != {len(ref)}"
    pd = max(abs(g.pts - r.clip_pts_s) for g, r in zip(got, ref))
    assert pd == 0.0, f"pts diff {pd}"
    px = max(int(np.abs(g.bgr.astype(np.int16) - r.bgr).max()) for g, r in zip(got, ref))
    assert px == 0, f"pixel diff {px}"
    return len(got), len(ref), pd, px


def test_golden_synth_nonzero_start(synth):
    assert info(synth)["start_time"] not in (None, "0.000000")
    n, *_ = compare(synth, 12.5, 12.5, 0.0, None)
    assert n >= 30


def test_golden_synth_window(synth):
    s0 = float(info(synth)["start_time"])
    n, *_ = compare(synth, 12.5, 12.5, s0 + 0.5, s0 + 1.5)
    assert 10 <= n <= 14


def test_golden_comparison_can_fail(synth):
    """Fault case: a different fps must be caught by the golden comparison."""
    with pytest.raises(AssertionError):
        compare(synth, 12.5, 15.0, 0.0, None)


def test_no_duplicates_min_step(synth):
    pts = [f.pts for f in FrameSource(synth, lambda: True, fps=12.5)]
    assert all(b - a >= 1 / 12.5 - 1e-3 for a, b in zip(pts, pts[1:]))


def test_stall_raises(tmp_path, synth):
    p = tmp_path / "stall.ts"
    p.write_bytes(synth.read_bytes()[: 188 * 400])
    with pytest.raises(StalledError, match="did not grow"):
        list(FrameSource(p, lambda: False, stall_s=1.0))


def test_garbage_raises(tmp_path):
    p = tmp_path / "bad.ts"
    p.write_bytes(os.urandom(188 * 2000))
    with pytest.raises(FrameSourceError):
        list(FrameSource(p, lambda: True))


def test_skip_to_live_reports(tmp_path, synth):
    """Growing file, consumer starts late; skip_to_live restarts at the end and reports counts."""
    data = synth.read_bytes()
    p = tmp_path / "g.ts"
    cut = (len(data) * 6 // 10) // 188 * 188
    cut2 = (len(data) * 8 // 10) // 188 * 188
    p.write_bytes(data[:cut])
    closed = threading.Event()
    src = FrameSource(p, closed.is_set, fps=None)
    it = iter(src)
    first = next(it)
    time.sleep(0.5)
    with open(p, "ab") as f:
        f.write(data[cut:cut2])
    rep = src.skip_to_live()
    with open(p, "ab") as f:
        f.write(data[cut2:])
    closed.set()
    rest = list(it)
    assert rest and rest[0].pts > first.pts
    assert rep.resume_offset == cut2 and rep.bytes_skipped >= 0
    assert rep.last_pts_before == first.pts and src.skips == [rep]
    assert rep.frames_dropped_queued >= 0 and len(rest) < 89


@need_real
def test_golden_real_full_and_window():
    n, _, pd, px = compare(REAL, 12.5, 12.5, 0.0, None)
    assert n > 150
    n2, *_ = compare(REAL, 12.5, 12.5, 12.0, 17.0)
    assert 50 <= n2 <= 52
    print(f"golden real: n={n} pts diff={pd} pixel diff={px}")


def packet_table(path: Path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time,pos,size",
                          "-of", "json", str(path)], capture_output=True, check=True).stdout
    return [(float(p["pts_time"]), int(p["pos"]) + int(p["size"])) for p in json.loads(out)["packets"]]


@need_real
def test_growing_file_lag(tmp_path):
    data = REAL.read_bytes()
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(REAL)],
                               capture_output=True, check=True, text=True).stdout)
    rate = len(data) / dur  # bytes per second of media
    p = tmp_path / "live.ts"
    p.write_bytes(b"")
    closed = threading.Event()
    log: list[tuple[int, float]] = []  # (end offset, wall time after write)

    def writer():
        chunk = 188 * 50
        t0 = time.monotonic()
        with open(p, "ab") as f:
            for i in range(0, len(data), chunk):
                f.write(data[i:i + chunk])
                f.flush()
                log.append((min(i + chunk, len(data)), time.time()))
                nxt = t0 + (i + chunk) / rate
                time.sleep(max(0.0, nxt - time.monotonic()))
        closed.set()

    th = threading.Thread(target=writer)
    th.start()
    got = list(FrameSource(p, closed.is_set, fps=12.5))
    th.join()
    ref = list(iter_frames(REAL, 0.0, t_start=0.0, t_end=None, fps=12.5, size=(1280, 720)))
    assert [g.pts for g in got] == [r.clip_pts_s for r in ref]
    assert all(np.array_equal(g.bgr, r.bgr) for g, r in zip(got, ref))
    pk = packet_table(REAL)
    lags = []
    for g in got:
        # the frame is decodable once its packet and later-PTS packets needed for reorder are written: use the packet
        # with the smallest pts >= g.pts after which decode order allows output; bound: the end of the packet for g.pts.
        end = next(e for t, e in pk if abs(t - g.pts) < 1e-4)
        wt = next(w for off, w in log if off >= end)
        lags.append(g.wall_time - wt)
    print('lag by frame', [round(x,2) for x in lags])
    lags.sort()
    med, p95 = statistics.median(lags), lags[int(0.95 * (len(lags) - 1))]
    print(f"growing lag: n={len(lags)} median={med:.3f}s p95={p95:.3f}s min={lags[0]:.3f}s max={lags[-1]:.3f}s")
    assert med < 2.0 and p95 < 3.0


@pytest.fixture(scope="module")
def audio_first(tmp_path_factory) -> Path:
    """Audio from 0 s, video from 3 s: the small probe (0.5 s) sees only audio, as on the Hangzhou cut (2.6 s lead)."""
    p = tmp_path_factory.mktemp("af") / "audio_first.ts"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=6",
                    "-itsoffset", "3", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30:duration=3",
                    "-map", "0:a", "-map", "1:v", "-c:a", "aac", "-c:v", "libx264", "-g", "15",
                    "-f", "mpegts", str(p)], check=True)
    return p


def test_audio_first_segment_retries_once_and_matches_the_reference(audio_first):
    src = FrameSource(audio_first, lambda: True, fps=12.5)
    got = list(src)
    ref = list(iter_frames(audio_first, 0.0, fps=12.5, size=(1280, 720)))
    assert len(src.retries) == 1
    r = src.retries[0]
    assert r.probe == frames.RETRY_PROBE and r.offset == 0 and frames.NO_STREAM in r.reason
    assert len(got) >= 30 and [g.pts for g in got] == [x.clip_pts_s for x in ref]


def test_fault_audio_first_without_a_larger_probe_fails(audio_first, monkeypatch):
    """Fault case: if the retry used the same small probe, the source must fail, not loop or yield nothing silently."""
    monkeypatch.setattr(frames, "RETRY_PROBE", frames.PROBE)
    src = FrameSource(audio_first, lambda: True, fps=12.5)
    with pytest.raises(FrameSourceError, match="ffmpeg failed"):
        list(src)
    assert len(src.retries) == 1


def test_video_only_file_does_not_retry(synth):
    src = FrameSource(synth, lambda: True, fps=12.5)
    assert len(list(src)) >= 30 and src.retries == []
