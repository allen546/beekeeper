"""Cached signs equal the frozen `anchor_tracklets` on the real file (golden clip, first 25 s of the match)."""
from __future__ import annotations

import json
import time

import pytest

from beekeeper.frames import FrameSource
from beekeeper.live_signs import LiveCrops, SignCache
from ftc_stats.track import signs as S
from ftc_stats.track.solve import build_tracklets, clean_dets, seed_starts
from live_common import MS, TEAMS, TS, load, need_golden

T_END = 25.0


@pytest.fixture(scope="module")
def prepared():
    det = load("det.json")["samples"]
    samples = [{"t": s["t"], "dets": clean_dets(s["dets"])} for s in det if s["t"] <= T_END]
    seed_t, seed_dets = seed_starts(samples, 4, t_start=0.0)
    trks, seed_ids = build_tracklets(samples, seed_t, seed_dets)
    crops = LiveCrops()
    by_t = {s["t"]: s for s in det}
    for fr in FrameSource(TS, lambda: True, fps=12.5, start_pts=MS - 1.0, end_pts=MS + T_END):
        t = round(fr.pts - MS, 4)
        crops.add(t, fr.bgr, [d["box"] for d in by_t[t]["dets"] if d["tag"] != "out"])
    real = S.anchor_tracklets(TS, MS, trks, TEAMS, always_ids=set(seed_ids))
    return trks, set(seed_ids), crops, real


@need_golden
def test_cached_anchors_equal_uncached(prepared):
    trks, seeds, crops, real = prepared
    assert any(v["reads"] for v in real.values()), "the reference reads no sign: the test could not fail"
    orig = S.iter_frames, S.ctc_crop_evidence
    got = SignCache(crops).anchor(TS, MS, trks, TEAMS, always_ids=seeds)
    assert got == real
    assert (S.iter_frames, S.ctc_crop_evidence) == orig, "module globals of signs.py must be restored"


@need_golden
def test_fault_wrong_crops_are_caught(prepared):
    """Fault case: crops of the wrong frames (shifted by 2 s) must change the result."""
    trks, seeds, crops, real = prepared
    bad = LiveCrops()
    ts = sorted(crops.by_t)
    for a, b in zip(ts, ts[25:]):
        bad.times.append(a)
        bad.by_t[a] = crops.by_t[b]
    got = SignCache(bad).anchor(TS, MS, trks, TEAMS, always_ids=seeds)
    assert got != real


@need_golden
def test_second_call_is_all_cache_hits(prepared):
    trks, seeds, crops, real = prepared
    c = SignCache(crops)
    c.anchor(TS, MS, trks, TEAMS, always_ids=seeds)
    calls = c.stats.ocr_calls
    assert c.anchor(TS, MS, trks, TEAMS, always_ids=seeds) == real
    assert c.stats.ocr_calls == calls and c.stats.tracklet_hits == len(trks)


@need_golden
def test_async_gives_zeros_first_then_the_exact_result(prepared):
    trks, seeds, crops, real = prepared
    c = SignCache(crops)
    c.start_worker()
    try:
        first = c.anchor_async(TS, MS, trks, TEAMS, always_ids=seeds)
        assert all(all(v == 0.0 for v in a["team_ll"].values()) for a in first.values())
        t0 = time.time()
        while time.time() - t0 < 120 and (c._pending or c.worker_busy_s == 0.0 or c._worker_working()):
            time.sleep(0.2)
        second = c.anchor_async(TS, MS, trks, TEAMS, always_ids=seeds)
    finally:
        c.stop_worker()
    assert second == real
