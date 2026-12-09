"""Golden test of the live overlay reader on real video: CNHAQ1 (Hangzhou) 2026-11-28, raw 8250980/082505_006.ts, Q010.

Input: ~/Desktop/beekeeper-data/overlay_test/q010_q013.ts (cut on the Pi with ffmpeg -copyts -c copy, video only, so
frame PTS equal the raw file's PTS; see the note in golden_cnhaq1_q010_q013.json). A piece around Q010 (-ss 30 and -t 190 count from the file's first PTS 243.1: PTS 276.5 to about 466) is cut
here and read through FrameSource. Expected values: the lab clip manifest (start; teams) and FTCScout (teams; tips).
The four-match table is produced by scripts/overlay_golden.py (see the commit message).
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from beekeeper.frames import FrameSource
from beekeeper.overlay_live import OverlayReader, run

SRC = Path(os.environ.get("BEEKEEPER_OVERLAY_TEST", Path.home() / "Desktop/beekeeper-data/overlay_test")) / "q010_q013.ts"
GOLD = json.loads((Path(__file__).parent / "data/overlay_live/golden_cnhaq1_q010_q013.json").read_text())
_need = pytest.mark.skipif(not SRC.exists(), reason=f"{SRC} absent (cut from Hangzhou CNHAQ1 raw on the Pi)")


def need(f):
    """Real video or models: skip when the data is absent, and mark slow (run with -m slow)."""
    return pytest.mark.slow(_need(f))


@pytest.fixture(scope="module")
def q010(tmp_path_factory):
    p = tmp_path_factory.mktemp("ov") / "q010.ts"
    subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-copyts", "-ss", "30", "-t", "190", "-i", str(SRC), "-c", "copy",
                    "-map", "0:v:0", "-muxdelay", "0", "-f", "mpegts", str(p)], check=True)
    reader = OverlayReader()
    return list(run(FrameSource(p, lambda: True, fps=12.5), reader)), reader


@need
def test_q010_start_identity_tips_against_manifest_and_ftcscout(q010):
    ev, _ = q010
    g = next(m for m in GOLD["matches"] if m["match_id"] == "CNHAQ1-Q010")
    start = [e for e in ev if e["type"] == "match_start"]
    assert len(start) == 1
    assert abs(start[0]["pts"] - g["raw_start_s"]) <= 0.2  # task bound; the error bound of the event is 0.05
    ident = next(e for e in ev if e["type"] == "identity")
    assert ident["status"] == "ok" and ident["header"]["label"] == "Q010"
    assert {k: sorted(ident["teams"][k]) for k in ("red", "blue")} == g["ftcscout_teams"]
    summ = next(e for e in ev if e["type"] == "match_summary")
    assert summ["tips"] == g["ftcscout_tips"] and not summ["start_conflict"]
    end = next(e for e in ev if e["type"] == "match_end")
    assert abs(end["pts"] - g["raw_end_s"]) <= 0.2 and end["status"] == "ok"


@need
def test_q010_tip_timeline_is_monotone_and_ends_at_ftcscout_count(q010):
    ev, _ = q010
    for side in ("red", "blue"):
        counts = [e["count"] for e in ev if e["type"] == "tip" and e["side"] == side]
        assert counts == sorted(counts) and not [e for e in ev if e["type"] == "tip" and e["decrease"]]
    # AUTO TIPs: the count shown at the AUTO end (clock hand icon) equals FTCScout autoHiveTips
    g = next(m for m in GOLD["matches"] if m["match_id"] == "CNHAQ1-Q010")
    auto_end = next(e["pts"] for e in ev if e["type"] == "phase" and e["phase"] == "transition")
    for side in ("red", "blue"):
        at = [e["count"] for e in ev if e["type"] == "tip" and e["side"] == side and e["pts"] <= auto_end]
        assert (at[-1] if at else 0) == g["ftcscout_auto_hive_tips"][side]


@need
def test_q010_runs_faster_than_real_time_with_margin(q010):
    _, reader = q010
    assert reader.n / reader.feed_s > 12.5 * 4  # reader alone, at least 4x the 12.5 fps stream (measured about 190 fps)
