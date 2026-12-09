"""No guess: when the registration is not status ok, the tracker writes status manual and no positions."""
from __future__ import annotations

import json

import numpy as np

from beekeeper.frames import Frame
from beekeeper.live_track import LiveConfig, LiveTracker


def test_manual_registration_writes_status_and_no_tracks(tmp_path):
    frames = (Frame(np.zeros((720, 1280, 3), np.uint8), i / 12.5, 0.0, 0) for i in range(14 * 13))
    cfg = LiveConfig(event="CNHAQ1", out_path=tmp_path / "live.jsonl", clip_path=tmp_path / "x.ts")
    res = LiveTracker(cfg, None, None, match_start_s=0.0).run(frames)
    lines = [json.loads(x) for x in (tmp_path / "live.jsonl").read_text().splitlines()]
    assert res.status == "manual" and res.reason
    assert [l["kind"] for l in lines] == ["status"] and lines[0]["status"] == "manual"
    assert res.det_samples == []
