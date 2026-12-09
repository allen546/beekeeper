"""Tests for the live overlay reader (I3 + TIP timeline).

Unit part: the clock state machine on synthetic read sequences (each rule of the module docstring) and the
reader on stored overlay frames in tests/data/overlay_live (copied from the lab repo tests/data, golden values
as documented there). Golden on real video: tests/test_overlay_live_golden.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from beekeeper.clock_phase import MatchClock
from beekeeper.overlay_live import OverlayReader
from beekeeper.overlay_votes import IdentityVoter, TipTimeline
from ftc_stats.stage1.clock import ClockRead

D = Path(__file__).parent / "data" / "overlay_live"
STEP = 0.1  # read spacing of 30 fps video sampled at 12.5 fps


def cr(icon, v):
    return ClockRead(icon, v, f"{v // 60}:{v % 60:02d}", 1.0)


def drive(mc, reads, t0=100.0):
    """reads: (icon, value) per step, or None for bar absent, or 'unread'. Returns all events."""
    ev = []
    for k, r in enumerate(reads):
        t = t0 + k * STEP
        if r is None:
            ev += mc.update(t, t, False, None)
        elif r == "unread":
            ev += mc.update(t, t, True, ClockRead("robot", None, None, 0.0))
        else:
            ev += mc.update(t, t, True, cr(*r))
    return ev


def match_reads(start, t0=100.0, n_pre=5):
    """Clock reads of a perfect match whose start is `start` (source PTS), one per STEP from t0, until 0:00 + 1 s."""
    out, t = [], t0
    while t < start + 159:
        e = t - start
        if e < 0:
            out.append(("none", 150))
        elif e < 30:
            out.append(("robot", 150 - int(e)))
        elif e < 38:
            out.append(("hand", 38 - int(e)))
        elif e < 158:
            out.append(("gamepad", 158 - int(e)))
        else:
            out.append(("gamepad", 0))
        t += STEP
    return out


def by_type(ev, t):
    return [e for e in ev if e["type"] == t]


# ---- clock state machine ----

def test_full_match_phases_start_and_end():
    start = 110.04
    ev = drive(MatchClock(), match_reads(start))
    assert [e["phase"] for e in by_type(ev, "phase")] == ["pre", "AUTO", "transition", "TELEOP", "end"]
    s = by_type(ev, "match_start")
    assert len(s) == 1 and s[0]["method"] == "leave_2:30"
    assert abs(s[0]["pts"] - start) <= s[0]["err_s"] + 1e-6
    mc = MatchClock()
    drive(mc, match_reads(start))
    lo, hi, method = mc.start()  # AUTO end is the primary anchor (lab method); it agrees with the 2:30 exit here
    assert method == "auto_end" and lo < start <= hi
    end = by_type(ev, "match_end")
    assert len(end) == 1 and end[0]["status"] == "ok"
    assert abs(end[0]["pts"] - (start + 158)) <= 2 * STEP
    assert not by_type(ev, "start_conflict")


def test_start_error_bound_is_half_the_gap_between_reads():
    ev = drive(MatchClock(), match_reads(110.04))
    s = by_type(ev, "match_start")[0]
    assert s["err_s"] == pytest.approx(STEP / 2)


def test_joined_mid_match_gives_coarse_start_one_second_wide():
    """First read is robot 120: start is only known to 1 s (candidates.implied_start), method coarse."""
    ev = drive(MatchClock(), [("robot", 120)] * 3)
    s = by_type(ev, "match_start")[0]
    assert s["method"] == "coarse" and s["err_s"] == pytest.approx(0.5)
    assert not [e for e in ev if e["type"] == "match_start_update"]


def test_no_start_from_pre_match_hold():
    ev = drive(MatchClock(), [("none", 150)] * 20)
    assert not by_type(ev, "match_start") and [e["phase"] for e in by_type(ev, "phase")] == ["pre"]


def test_clock_regress_aborts_with_reason_not_a_guess():
    ev = drive(MatchClock(), [("robot", 150), ("robot", 149), ("gamepad", 100), ("robot", 140)])
    ab = by_type(ev, "match_abort")
    assert len(ab) == 1 and ab[0]["status"] == "manual" and "regress" in ab[0]["reason"]


def test_bar_absent_inside_match_aborts_after_limit():
    ev = drive(MatchClock(), [("robot", 150), ("robot", 149)] + [None] * 320)
    assert by_type(ev, "bar") and by_type(ev, "match_abort")[0]["reason"] == "bar_absent"


def test_unreadable_clock_run_is_reported_with_reason():
    ev = drive(MatchClock(), [("robot", 150)] + ["unread"] * 30)
    u = by_type(ev, "clock_unread")
    assert len(u) == 1 and u[0]["reason"]


def test_disagreeing_anchors_are_a_start_conflict():
    """AUTO end seen 2 s later than the 2:30 exit predicts: the lab cross-check fails -> flag, match_end manual."""
    reads = [("none", 150)] * 3 + [("robot", 150)] * 3 + [("robot", 149)] * 2 + [("robot", 148)] * 10
    reads += [("robot", 121)] * 3 + [("hand", 8)] * 3
    reads += [("gamepad", 120)] * 3 + [("gamepad", 1)] * 3 + [("gamepad", 0)]
    ev = drive(MatchClock(), reads)
    assert by_type(ev, "start_conflict")
    assert by_type(ev, "match_end")[0]["status"] == "manual"


def test_new_match_after_end_starts_over():
    mc = MatchClock()
    ev = drive(mc, match_reads(110.0) + [("none", 150)] * 3)
    assert mc.phase == "pre" and mc.start() is None
    assert len(by_type(ev, "match_end")) == 1


# ---- TIP timeline ----

def test_tip_timeline_confirms_change_after_two_reads_and_ignores_flicker():
    tl = TipTimeline()
    ev = []
    for k, v in enumerate([1, 1, 1, 10, 1, 1, 2, 2, 2]):  # '10' for one read is flicker
        ev += tl.update("red", v, None, 10 + k * 0.1, 0.0)
    tips = [e for e in ev if e["type"] == "tip"]
    assert [(e["count"], e["prev"]) for e in tips] == [(1, None), (2, 1)]
    assert tips[1]["pts"] == pytest.approx(10.6) and tips[1]["prev_read_pts"] == pytest.approx(10.5)
    assert tips[1]["err_s"] == pytest.approx(0.1)


def test_tip_none_read_carries_reason_once():
    tl = TipTimeline()
    ev = [e for k in range(5) for e in tl.update("blue", None, "0_boxes", k * 0.1, 0.0)]
    assert len(ev) == 1 and ev[0]["type"] == "tip_unread" and ev[0]["reason"] == "0_boxes"


# ---- reader on stored overlay frames ----

def canvas(*parts, y0=100):
    """1280x720 BGR frame with RGB images stacked from row y0 (header strip above the bar, as in the stream)."""
    f = np.zeros((720, 1280, 3), np.uint8)
    y = y0
    for p in parts:
        a = np.asarray(Image.open(D / p).convert("RGB"))
        f[y:y + a.shape[0]] = a[..., ::-1]
        y += a.shape[0]
    return f


class F:
    def __init__(self, bgr, pts):
        self.bgr, self.pts, self.wall_time = bgr, pts, 1000.0 + pts


def feed_all(rd, frames):
    ev = []
    for f in frames:
        ev += rd.feed(f)
    return ev


@pytest.fixture(scope="module")
def reader_events():
    """Q003 bar (gamepad icon, 'hand 6' at t39.5 in the lab) is not enough for a match; so build one:
    3 calibration frames, AUTO frames (cnshq2_q009 t25: robot 125, TIP 1/1), then TELEOP frames (t156: TIP 4/7)."""
    rd = OverlayReader()
    auto = canvas("cnshq2_q009_bar_t25.png")
    tele = canvas("cnshq2_q009_bar_t156.png")
    frames = [F(auto, k * 1.0) for k in range(3)] + [F(auto, 3.0 + k * 0.1) for k in range(4)]
    frames += [F(tele, 4.0 + k * 0.1) for k in range(4)]
    return feed_all(rd, frames), rd


def test_calibration_finds_the_clock_box(reader_events):
    cal = [e for e in reader_events[0] if e["type"] == "calibrated"]
    assert len(cal) == 1 and (cal[0]["box"]["x"], cal[0]["box"]["y"], cal[0]["box"]["w"], cal[0]["box"]["h"]) == (572, 100, 136, 120)


def test_stored_frames_clock_and_phase(reader_events):
    clk = [(e["icon"], e["value_s"]) for e in reader_events[0] if e["type"] == "clock"]
    assert clk == [("robot", 125), ("gamepad", 2)]  # lab golden: tests/stage1 clock reads of these two strips
    assert [e["phase"] for e in reader_events[0] if e["type"] == "phase"] == ["AUTO", "TELEOP"]


def test_stored_frames_tip_timeline(reader_events):
    tips = [(e["side"], e["prev"], e["count"]) for e in reader_events[0] if e["type"] == "tip"]
    # golden values: tests/stage1/test_tip_counter.py (t25: red 1, blue 1; t156: red 4, blue 7)
    assert sorted(tips, key=str) == sorted([("red", None, 1), ("blue", None, 1), ("red", 1, 4), ("blue", 1, 7)], key=str)


def test_stored_frames_identity_ok():
    rd = OverlayReader(id_every_s=0.0)
    # header strip of CNHAQ1-Q023 above the bar of CNHAQ1-Q003 (teams: lab golden in tests/stage1/test_overlay_id.py)
    f = canvas("CNHAQ1-Q023_e60.png", "cnhaq1_q003_bar_t39.5.png")
    ev = feed_all(rd, [F(f, k * 1.0) for k in range(3)])
    assert [e["type"] for e in ev][0] == "calibrated" and not [e for e in ev if e["type"] == "identity"]
    # the hand-icon bar (Q003 t39.5) puts the clock in transition: start is coarse, identity reads begin 2 s after it
    ev = feed_all(rd, [F(f, 10.0 + k * 0.1) for k in range(60)])
    ident = [e for e in ev if e["type"] == "identity"]
    assert len(ident) == 1 and ident[0]["status"] == "ok"
    assert ident[0]["header"]["label"] == "Q023"
    assert ident[0]["teams"]["red"] == [19419, 37505] and ident[0]["teams"]["blue"] == [16093, 24255]


def test_unreadable_header_is_manual_with_reason_not_a_guess():
    rd = OverlayReader(id_every_s=0.0)
    f = canvas("USCALAESS3-test_match_raw.png", "cnhaq1_q003_bar_t39.5.png")  # header "Test Match": no known form
    ev = feed_all(rd, [F(f, k * 1.0) for k in range(3)] + [F(f, 10.0 + k * 0.1) for k in range(60)])
    ident = [e for e in ev if e["type"] == "identity"]
    assert len(ident) == 1 and ident[0]["status"] == "manual"
    assert ident[0]["header"]["status"] == "manual" and ident[0]["header"]["reason"].startswith("header_")
    assert ident[0]["teams"]["status"] == "ok"


def test_identity_voter_final_without_reads_is_manual():
    ev = IdentityVoter().decide(1.0, 1.0, final=True)
    assert ev["status"] == "manual" and ev["header"]["status"] == "manual" and ev["teams"]["status"] == "manual"


def test_calibration_manual_reported_when_no_bar():
    rd = OverlayReader()
    blank = F(np.zeros((720, 1280, 3), np.uint8), 0.0)
    ev = []
    for k in range(61):
        blank.pts = k * 1.0
        ev += rd.feed(blank)
    assert ev and ev[-1]["type"] == "calibration_manual" and ev[-1]["status"] == "manual"
