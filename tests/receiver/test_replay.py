"""Replay streamer: same files and manifest as the recorder, paced at real time, files growing while open."""
import json
import subprocess
import threading
import time
from pathlib import Path

import pytest

from beekeeper.receiver.replay import ffmpeg_cmd, replay


@pytest.fixture(scope="module")
def src(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("src") / "src.ts"
    # 6 s, 30 fps, keyframe every 1 s so 2 s segments can cut cleanly (live streams have GOPs of 1-4 s)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=30", "-t", "6",
                    "-c:v", "libx264", "-g", "30", "-pix_fmt", "yuv420p", "-f", "mpegts", str(p)], check=True)
    return p


def test_cmd_matches_recorder_shape():
    c = ffmpeg_cmd(["a.ts", "b.ts"], "o/%03d.ts", 1800)
    assert c[c.index("-i") + 1] == "concat:a.ts|b.ts"
    for flag, val in (("-c", "copy"), ("-f", "segment"), ("-segment_time", "1800"), ("-reset_timestamps", "1")):
        assert c[c.index(flag) + 1] == val
    assert "-re" in c and "-re" not in ffmpeg_cmd(["a.ts"], "o/%03d.ts", 1800, realtime=False)


def test_replay_layout_manifest_and_pacing(src, tmp_path):
    sizes = []

    def watch():  # a reader sees the first segment while the replay still runs
        for _ in range(40):
            fs = sorted(tmp_path.glob("*/*/*.ts"))
            if fs:
                sizes.append(fs[0].stat().st_size)
            time.sleep(0.1)

    th = threading.Thread(target=watch)
    t0 = time.monotonic()
    th.start()
    entries = replay([str(src)], tmp_path, room="9999", segment_s=2, poll_s=0.2)
    wall = time.monotonic() - t0
    th.join()

    assert wall >= 5.0, f"not real time: 6 s of video took {wall:.1f} s"
    files = sorted(tmp_path.glob("*/9999/*.ts"))
    assert len(files) == 3
    assert [f.name[7:] for f in files] == ["000.ts", "001.ts", "002.ts"] and files[0].name[6] == "_"
    lines = [json.loads(l) for l in (tmp_path / "manifest.jsonl").read_text().splitlines()]
    assert [l["file"] for l in lines] == [str(f.relative_to(tmp_path)) for f in files]
    assert all(l["replay_of"] == [str(src)] and l["room_id"] == "9999" for l in lines)
    assert abs(sum(l["duration_s"] for l in lines) - 6.0) < 0.2
    assert entries == lines
    assert len(set(sizes)) > 1, f"first segment never seen growing: {sizes}"


def test_fast_mode_is_not_paced(src, tmp_path):
    """Fault case for the pacing check: without -re the same replay ends far faster than real time."""
    t0 = time.monotonic()
    replay([str(src)], tmp_path, segment_s=2, realtime=False, poll_s=0.1)
    assert time.monotonic() - t0 < 5.0
