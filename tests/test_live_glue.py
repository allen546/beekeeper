"""I7 glue: segment clock, chain across 2 segments, overlay events -> scheduler/stats, registration compare, scheduler additions."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from beekeeper import live_glue as G
from beekeeper.scheduler import MatchEvent, Params, Scheduler, SegInfo
from beekeeper.stats_live import TipChange

BJ = timezone(timedelta(hours=8))


def ts(rel, start_iso=None, dur=None):
    return {"path": rel, "manifest": {"start_utc": start_iso, "duration_s": dur} if start_iso else None}


# ---- segment clock
def test_clock_name_and_manifest_and_previous_duration():
    seg0, seg1, seg2 = "2026-11-28/8250980/082505_000.ts", "2026-11-28/8250980/082505_001.ts", "2026-11-28/8250980/082505_002.ts"
    t0 = datetime(2026, 11, 28, 8, 25, 5, tzinfo=BJ).timestamp()
    ents = {}
    c = G.SegClock(lambda: ents, lambda rel: 1.4, seg_len_s=120)
    assert c.base(seg0) == t0 and c.base(seg2) == t0 + 240                       # name + index * segment length
    assert c.wall(seg0, 11.4) == t0 + 10.0                                       # video start 1.4 is subtracted
    ents[seg0] = ts(seg0, datetime.fromtimestamp(t0 + 0.7, timezone.utc).isoformat(), 120.4)
    assert c.base(seg0) == pytest.approx(t0 + 0.7) and c.base(seg1) == pytest.approx(t0 + 120.8)   # previous start + duration
    with pytest.raises(ValueError):
        c.base("whatever.ts")


# ---- chain
def test_chain_offsets_and_to_local_across_two_segments():
    ch = G.Chain()
    assert ch.note("a", 1.4) == 1.4
    assert ch.note("a", 119.9) == 119.9
    g = ch.note("b", 1.5)                                  # first frame of segment b follows 0.08 s after the last of a
    assert g == pytest.approx(119.9 + G.STEP_S)
    assert ch.note("b", 10.5) == pytest.approx(119.9 + G.STEP_S + 9.0)
    assert ch.to_local(100.0) == ("a", 100.0)
    seg, lp = ch.to_local(119.9 + G.STEP_S + 9.0)
    assert seg == "b" and lp == pytest.approx(10.5)
    ch.reset()
    assert ch.note("c", 3.0) == 3.0                        # a gap or restart starts a new chain


# ---- overlay events -> scheduler events, TIPs, labels
def ov_start(pts=100.0):
    return {"type": "match_start", "pts": pts, "wall_time": 0, "err_s": 0.05, "method": "leave_2:30", "lo": pts - .05, "hi": pts + .05}


def ident(label="Q010", ok=True):
    h = {"status": "ok", "kind": "Q", "number": 10, "label": label} if ok else {"status": "manual", "reason": "header_unread"}
    t = {"status": "ok", "red": [1, 2], "blue": [3, 4]} if ok else {"status": "manual", "reason": "teams_unread_or_disagree"}
    return {"type": "identity", "status": "ok" if ok else "manual", "pts": 112, "wall_time": 0, "header": h, "teams": t, "reads": 5}


def book(ch=None):
    ch = ch or G.Chain()
    ch.note("s0", 0.0)
    return G.MatchBook(ch.to_local, lambda s, p: 1000.0 + p, "live"), ch


def test_start_end_become_scheduler_events_with_segment_and_local_pts():
    b, ch = book()
    ch.note("s0", 119.9)
    acts = b.feed(ov_start(100.0))
    kinds = [a[0] for a in acts]
    assert kinds == ["sched", "start"]
    ev = acts[0][1]
    assert isinstance(ev, MatchEvent) and ev == MatchEvent("match_start", "s0", 100.0, 1100.0, "live")
    assert acts[1][1].mid == "m1100"
    ch.note("s1", 1.5)                                      # the match runs into segment 2
    g_end = ch.note("s1", 40.0)
    acts = b.feed({"type": "match_end", "pts": g_end, "wall_time": 0, "status": "ok", "err_s": .1})
    ev = acts[0][1]
    assert ev.kind == "match_end" and ev.segment == "s1" and ev.pts == pytest.approx(40.0)
    acts = b.feed({"type": "match_summary", "pts": g_end + 3, "wall_time": 0, "tips": {"red": 1, "blue": 0}, "tip_changes": 1})
    assert acts[0][0] == "summary" and acts[0][1].status == "closed" and b.cur is None


def test_tip_event_becomes_tipchange_in_match_time_and_identity_label():
    b, _ = book()
    b.feed(ov_start(100.0))
    acts = b.feed({"type": "tip", "side": "red", "count": 2, "pts": 130.5, "wall_time": 0, "err_s": 0.1})
    tc = acts[0][2]
    assert tc == TipChange("red", 2, 30.5, "overlay")
    acts = b.feed(ident())
    rec = acts[0][1]
    assert rec.identity["teams"] == {"red": ["1", "2"], "blue": ["3", "4"]}
    assert G.match_label("CNHAQ1", rec.asdict()) == ("CNHAQ1-Q010", "ok")


def test_unread_identity_gives_timestamp_id_and_manual_never_a_guess():
    b, _ = book()
    b.feed(ov_start())
    rec = b.feed(ident(ok=False))[0][1]
    assert rec.identity["status"] == "manual" and rec.identity["teams"] is None and rec.identity["reason"]["header"] == "header_unread"
    assert G.match_label("CNHAQ1", rec.asdict()) == ("CNHAQ1-m1100", "manual")


def test_abort_and_events_without_a_match_are_handled():
    b, _ = book()
    assert b.feed({"type": "tip", "side": "red", "count": 1, "pts": 5, "wall_time": 0}) == []      # no match open: ignored
    b.feed(ov_start())
    acts = b.feed({"type": "match_abort", "pts": 120, "wall_time": 0, "reason": "bar_absent"})
    assert acts[0][0] == "abort" and acts[0][1].status == "manual" and "bar_absent" in acts[0][1].reason


# ---- registration
def H(dx_in=0.0, dy_in=0.0, s=0.25):
    """Image pixel -> field inch (the frozen convention of `corner_error`): a shift of dx_in moves every corner by dx_in."""
    return [[s, 0, -160.0 + dx_in], [0, s, -90.0 + dy_in], [0, 0, 1]]


def test_registration_compare_threshold_in_inches():
    last = {"status": "ok", "H": H()}
    near = G.compare_registration(last, {"status": "ok", "H": H(dx_in=1.0)}, 2.0)       # 1 in
    far = G.compare_registration(last, {"status": "ok", "H": H(dx_in=3.0)}, 2.0)       # 3 in apart
    bad = G.compare_registration(last, {"status": "manual", "H": None, "reason": "band not found"}, 2.0)
    assert near["action"] == "keep_last_good" and near["corner_in_max"] == pytest.approx(1.0, abs=0.05)
    assert far["action"] == "switch_to_plate" and far["corner_in_max"] > 2.0
    assert bad["action"] == "plate_unavailable" and "band not found" in bad["reason"]
    # fault: a threshold of 5 in must keep the 3 in disagreement (the decision depends on the threshold)
    assert G.compare_registration(last, {"status": "ok", "H": H(dx_in=3.0)}, 5.0)["action"] == "keep_last_good"


def test_reg_store_keeps_only_ok_registrations(tmp_path):
    st = G.RegStore(tmp_path)
    (tmp_path / "f_ok.json").write_text(json.dumps({"status": "ok", "H": H()}))
    (tmp_path / "f_bad.json").write_text(json.dumps({"status": "manual", "H": None}))
    assert st.get("r", "v") is None
    assert st.put("r", "v", tmp_path / "f_ok.json", "CNHAQ1-Q010") and st.get("r", "v")["from_match"] == "CNHAQ1-Q010"
    assert not st.put("r2", "v", tmp_path / "f_bad.json", "x") and st.get("r2", "v") is None
    assert st.get("r", "other_view") is None


# ---- scheduler additions
def test_stream_ended_journals_open_match_manual_and_unblocks_the_backlog(tmp_path):
    s = Scheduler(tmp_path / "j.jsonl", tmp_path / "jobs", Params())
    s.on_event(MatchEvent("match_start", "seg", 292.9, 1000.0))
    assert s.on_clock()
    ids = s.stream_ended("stream ended")
    assert ids == ["m1000"] and not s.on_clock() and "open:m1000" in s.manual
    segs = {"seg": SegInfo("seg", 400.0, "complete", 400.0)}
    assert s.next_job(1500.0, segs, None).job is not None                 # backlog may run now
    s2 = Scheduler(tmp_path / "j.jsonl", tmp_path / "jobs", Params())     # the manual record survives a restart
    assert "open:m1000" in s2.manual


def test_mark_manual_kills_a_job_for_good(tmp_path):
    s = Scheduler(tmp_path / "j.jsonl", tmp_path / "jobs", Params())
    s.on_event(MatchEvent("match_start", "seg", 100.0, 1000.0))
    s.on_event(MatchEvent("match_end", "seg", 258.0, 1158.0))
    segs = {"seg": SegInfo("seg", 400.0, "complete", 400.0)}
    j = s.next_job(1200.0, segs).job
    assert j.id == "final_m1000"
    s.mark_manual("job:" + j.id, "identity unknown", j.id)
    assert s.next_job(1200.0, segs).job is None or s.next_job(1200.0, segs).job.id != j.id
