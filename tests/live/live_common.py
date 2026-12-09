"""Shared paths for the live tracker tests. Real-data tests skip when the golden data is absent."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

DATA = Path.home() / "Desktop/beekeeper-data"
GOLD = DATA / "golden/new_CNHAQ1-Q007"
TS = DATA / "live_track/golden.ts"
SHIFT = 1.4          # the .ts container adds 1.4 s to the mp4 clock (ffprobe: video start 0.294 -> 1.694)
MS_MP4 = 8.694       # match_start_s of the golden clip (manifest)
MS = MS_MP4 + SHIFT
TEAMS = {"red": ["16093", "21981"], "blue": ["23845", "36911"]}
REPO = Path(__file__).resolve().parents[2]

_need_golden = pytest.mark.skipif(not (TS.exists() and GOLD.exists()), reason="golden clip .ts or golden outputs absent")


def need_golden(f):
    """Real video or models: skip when the data is absent, and mark slow (run with -m slow)."""
    return pytest.mark.slow(_need_golden(f))


def load(name: str):
    return json.loads((GOLD / name).read_text())
