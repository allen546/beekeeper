"""Tests for the shared streaming clip reader (synthetic ffmpeg clips, including audit E1 offset)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ftc_stats import clip_reader as cr


def _make_clip(path: Path, *, duration: float = 4.0, fps: int = 30, size: str = "320x180",
               ts_offset: float = 0.0) -> Path:
    """Create a clip where each frame encodes its frame index visually (testsrc2) with known PTS."""
    cmd = [
        "ffmpeg", "-hide_banner", "-v", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc2=size={size}:rate={fps}:duration={duration}",
        "-c:v", "libx264", "-g", str(fps), "-pix_fmt", "yuv420p",
    ]
    if ts_offset:
        cmd += ["-output_ts_offset", str(ts_offset)]
    cmd.append(str(path))
    subprocess.run(cmd, check=True)
    return path


def test_iter_frames_exact_window_and_fps(tmp_path: Path) -> None:
    clip = _make_clip(tmp_path / "a.mp4", duration=4.0, fps=30)
    samples = list(cr.iter_frames(clip, match_start_s=1.0, t_start=0.5, t_end=2.0, fps=5.0, size=(320, 180)))
    ts = [round(s.match_t_s, 3) for s in samples]
    assert ts == [0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9]
    assert all(s.bgr.shape == (180, 320, 3) and s.bgr.dtype == np.uint8 for s in samples)
    assert all(abs(s.clip_pts_s - (s.match_t_s + 1.0)) < 1e-4 for s in samples)


def test_nonzero_start_time_audit_e1(tmp_path: Path) -> None:
    """Fault test for audit E1: non-zero container start_time must not shift -ss seek or PTS."""
    # MPEG-TS preserves large non-zero start PTS cleanly.
    clip = _make_clip(tmp_path / "shifted.ts", duration=4.0, fps=25, ts_offset=20.0)
    info = cr.probe_clip(clip)
    assert info.video_start_s >= 19.5

    match_start = info.video_start_s + 1.0
    samples = list(cr.iter_frames(clip, match_start_s=match_start, t_start=0.4, t_end=1.2,
                                  fps=5.0, size=None, seek_margin_s=0.5))
    assert len(samples) >= 4
    assert abs(samples[0].match_t_s - 0.4) < 0.05
    assert abs(samples[-1].match_t_s - 1.2) < 0.05


def test_crop_matches_full_frame_pixels(tmp_path: Path) -> None:
    clip = _make_clip(tmp_path / "c.mp4", duration=2.0, fps=30, size="320x180")
    full = next(cr.iter_frames(clip, match_start_s=0.5, t_start=0.2, t_end=0.5, size=(640, 360)))
    box = (51, 37, 152, 114)  # odd origin and odd dimensions
    cropped = next(cr.iter_frames(clip, match_start_s=0.5, t_start=0.2, t_end=0.5, size=(640, 360), crop=box))
    assert cropped.bgr.shape == (114 - 37, 152 - 51, 3)
    assert abs(cropped.clip_pts_s - full.clip_pts_s) < 1e-6
    x0, y0, x1, y1 = box
    assert np.array_equal(cropped.bgr, full.bgr[y0:y1, x0:x1])


def test_keyframes_only_and_early_break(tmp_path: Path) -> None:
    clip = _make_clip(tmp_path / "kf.mp4", duration=4.0, fps=30)
    kfs = list(cr.iter_frames(clip, match_start_s=0.0, t_start=0.0, t_end=4.0, keyframes_only=True, size=None))
    assert 3 <= len(kfs) <= 5
    # Early break must terminate ffmpeg cleanly without raising.
    it = cr.iter_frames(clip, match_start_s=0.0, t_start=0.0, t_end=4.0, size=None)
    first = next(it)
    assert first.bgr.shape == (180, 320, 3)
    it.close()


def test_iter_match_frames_and_errors(tmp_path: Path) -> None:
    clips_root = tmp_path / "clips"
    (clips_root / "EV1").mkdir(parents=True)
    _make_clip(clips_root / "EV1" / "EV1-Q001.mp4", duration=2.0, fps=30)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"match_id": "EV1-Q001", "superseded_by": "r2", "clip": {"rel_path": "bad", "match_start_s": 0}}) + "\n"
        + json.dumps({"match_id": "EV1-Q001", "clip": {"rel_path": "EV1/EV1-Q001.mp4", "match_start_s": 0.5}}) + "\n"
    )
    samples = list(cr.iter_match_frames("EV1-Q001", manifest, clips_root, t_start=0.0, t_end=0.5, fps=5.0, size=None))
    assert len(samples) == 3
    assert abs(samples[0].match_t_s) < 0.05

    with pytest.raises(ValueError, match="crop"):
        next(cr.iter_frames(clips_root / "EV1" / "EV1-Q001.mp4", 0.0, size=(320, 180), crop=(0, 0, 400, 100)))
    with pytest.raises(FileNotFoundError):
        next(cr.iter_frames(tmp_path / "missing.mp4", 0.0))
