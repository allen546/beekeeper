"""I7 backlog runner pieces on synthetic TS segments: cut, 2-segment concat, frame-grid check against the frozen reader."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from beekeeper import live_backlog as B
from beekeeper import live_glue as G
from ftc_stats.clip_reader import iter_frames


@pytest.fixture(scope="module")
def segs(tmp_path_factory):
    d = tmp_path_factory.mktemp("mirror")
    sub = d / "2026-12-08" / "room"
    sub.mkdir(parents=True)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=30:duration=20",
                    "-c:v", "libx264", "-g", "30", "-keyint_min", "30", "-sc_threshold", "0", "-bf", "0", "-f", "segment", "-segment_time", "10",
                    "-reset_timestamps", "1", "-segment_format", "mpegts", str(sub / "120000_%03d.ts")], check=True)
    return d, "2026-12-08/room/120000_000.ts", "2026-12-08/room/120000_001.ts"


def pts_of(p: Path) -> list[float]:
    return B.packet_pts(p)


def test_single_cut_keeps_source_pts(segs, tmp_path):
    d, s0, _ = segs
    info = B.cut_clip(d, [[s0, 3.0, 8.0]], tmp_path / "clip.ts")
    src = {round(x, 3) for x in pts_of(d / s0)}
    assert all(round(x, 3) in src for x in pts_of(tmp_path / "clip.ts"))        # same timestamps as the segment (-copyts)
    assert 3.0 <= info["start"] <= 4.1 and 7.9 <= info["end"] <= 8.2   # keyframe at or before the asked start


def test_two_segment_clip_is_continuous_and_part_one_is_unshifted(segs, tmp_path):
    d, s0, s1 = segs
    v0, v1 = G.ffprobe_video(d / s0), G.ffprobe_video(d / s1)
    info = B.cut_clip(d, [[s0, 6.0, v0["start"] + 10.0], [s1, 0.0, 4.0]], tmp_path / "clip.ts")
    p = pts_of(tmp_path / "clip.ts")
    gaps = [b - a for a, b in zip(p, p[1:])]
    assert max(gaps) < 0.05 and min(gaps) > 0.02, f"pts not continuous at the junction: max step {max(gaps):.3f}"
    seg0 = {round(x, 3) for x in pts_of(d / s0)}
    assert round(p[0], 3) in seg0 and info["pieces"] == 2
    assert p[-1] > v0["start"] + 10.0 + 2.0           # part 2 continues after part 1
    assert not list(tmp_path.glob("piece*.ts"))


def test_batch_grid_equals_the_frozen_iter_frames_selection(segs):
    d, s0, _ = segs
    p = d / s0
    ms = G.ffprobe_video(p)["start"] + 3.0
    grid = B.batch_grid(pts_of(p), ms, t_start=-1.0, t_end=5.5)
    ref = [fs.clip_pts_s for fs in iter_frames(p, ms, t_start=-1.0, t_end=5.5, fps=12.5, size=(320, 180))]
    assert len(grid) == len(ref) > 40 and max(abs(a - b) for a, b in zip(grid, ref)) < 1e-3


def test_grid_check_catches_a_shifted_live_grid(segs, tmp_path):
    d, s0, _ = segs
    p = d / s0
    ms = G.ffprobe_video(p)["start"] + 3.0
    pts = pts_of(p)
    live = {"samples": [{"pts": round(t, 4)} for t in B.batch_grid(pts, ms)]}
    assert B.grid_equal(p, ms, live)[0]
    # a live run anchored one source frame later selects different frames: the check must say so (and not reuse)
    late = {"samples": [{"pts": round(t, 4)} for t in B.batch_grid([x for x in pts if x >= ms - 1.0 + 0.04], ms)]}
    ok, why = B.grid_equal(p, ms, late)
    assert not ok and "grid differs" in why


def test_scan_job_on_a_video_without_overlay_writes_done_and_no_matches(segs, tmp_path):
    d, s0, _ = segs
    out = tmp_path / "out"
    (d / (s0 + ".state.json")).write_text(json.dumps({"state": "complete", "reason": None, "held": 1}))
    job = {"id": "scan_x", "kind": "scan", "parts": [[s0, 0.0, 10.0]], "match": None, "reason": "t"}
    jf = tmp_path / "job.json"
    jf.write_text(json.dumps(job))
    rc = B.main(["--job", str(jf), "--out", str(out), "--mirror", str(d), "--event", "TEST"])
    assert rc == 0 and (out / "jobs" / "scan_x" / "DONE").exists()
    assert (out / "jobs" / "scan_x" / "events.jsonl").read_text() == ""
    assert json.loads((out / "jobs" / "scan_x" / "scan.json").read_text())["matches"] == []
