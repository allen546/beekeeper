"""Tests for I5: stats_live, ftcscout_match, event_table. Hand-made tracks have known answers; the golden match is CNHAQ1-Q007."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from beekeeper import event_table as ET
from beekeeper import ftcscout_match as FSM
from beekeeper import stats_live as S

DATA = Path(__file__).parent / "data"
HX = -40.0  # a made-up HIVE centre for hive_visits unit tests


def pt(t, x, y=0.0, tm="1", al="red", src="det"):
    return {"t": round(t, 4), "team": tm, "alliance": al, "x_in": x, "y_in": y, "src": src, "box": [0, 0, 20, 20], "conf": 0.9}


def stretch(t0, n, inside, step=0.1):
    """n samples from t0; inside = near the HIVE (x = HX), else far (x = 40)."""
    return [pt(t0 + i * step, HX if inside else 40.0) for i in range(n)]


# ---- Level 0 definitions

def test_visit_just_under_0_8_s_does_not_count_and_0_8_does():
    under = stretch(50.0, 8, True)    # 7 steps = 0.7 s
    exact = stretch(60.0, 9, True)    # 8 steps = 0.8 s
    far = stretch(52.0, 40, False)
    v = S.hive_visits(sorted(under + far + exact, key=lambda p: p["t"]), HX)
    assert [x["t0"] for x in v] == [60.0]
    assert v[0]["dur_s"] == pytest.approx(0.8)


def test_gap_under_1_s_merges_and_gap_of_1_s_does_not():
    a = stretch(50.0, 9, True)                       # 50.0-50.8
    gap_ok = stretch(50.9, 8, False)                 # out 50.9-51.6
    b = stretch(51.7, 9, True)                       # 51.7-52.5; start - prev end = 0.9 < 1 -> merge
    v = S.hive_visits(a + gap_ok + b, HX)
    assert len(v) == 1 and v[0]["t0"] == 50.0 and v[0]["t1"] == pytest.approx(52.5)
    a2 = stretch(60.0, 9, True)                      # 60.0-60.8
    gap2 = stretch(60.9, 9, False)                   # out until 61.7
    b2 = stretch(61.8, 9, True)                      # start - prev end = 1.0 -> two visits
    assert len(S.hive_visits(a2 + gap2 + b2, HX)) == 2


def test_visit_never_crosses_the_transition_and_each_phase_counts():
    pts = S._active(stretch(28.0, 20, True) + stretch(37.0, 20, True))  # 28-29.9 auto; 37-38.9 -> only 38.0+ is teleop
    v = S.hive_visits(pts, HX)
    assert [x["phase"] for x in v] == ["auto", "teleop"]


def test_level0_known_distance_speed_and_still():
    # red robot drives +x at 20 in/s for 10 s in AUTO (200 in), then stands still 6 s (t 10-16); a blue robot stands still
    red = [pt(i * 0.1, -50 + min(i * 0.1, 10.0) * 20.0, 30.0) for i in range(0, 160)]
    blue = [pt(i * 0.1, 50.0, -30.0, tm="2", al="blue") for i in range(0, 160)]
    l0 = S.level0({"1": red, "2": blue}, "red", speed_floor_in_s=2.0)
    assert l0["1"]["distance_in"] == pytest.approx(200.0, abs=1.0)
    assert l0["1"]["max_speed"]["p95_in_s"] == pytest.approx(20.0, abs=1.0)
    assert l0["1"]["max_speed"]["status"] == "above_floor"
    assert l0["2"]["distance_in"] == 0.0 and l0["2"]["max_speed"]["status"] == "below_floor"
    assert l0["2"]["still_time_s"] > 10.0 and 5.0 < l0["1"]["still_time_s"] < 7.0
    assert l0["1"]["auto_path"]["path_in"] == pytest.approx(200.0, abs=1.0)
    assert l0["1"]["max_speed"]["noise_floor_in_s"] == 2.0
    assert S.level0({"1": red}, "red")["1"]["max_speed"]["status"] == "floor_not_measured"


# ---- Level 1

def _l0(visits_by_team):
    return {tm: {"alliance": "red", "hive_visits": {"visits": [{"t0": t, "t1": t + 1, "dur_s": 1.0} for t in ts]}} for tm, ts in visits_by_team.items()}


def tl(*times, al="red", source="test_synthetic"):
    return [S.TipChange(al, i + 1, t, source) for i, t in enumerate(times)]


def test_solo_fill_first_interval_and_later_interval_ranges():
    l0 = _l0({"A": [5, 10, 40, 45, 50, 55]})   # B never visits: all intervals solo for A
    r = S.level1(l0, tl(20, 60))
    iv = r["alliances"]["red"]["intervals"]
    assert iv[0]["kind"] == "solo" and iv[0]["elements_per_tip"] == [5, 6] and iv[0]["k_visits"] == 2
    assert (iv[0]["per_visit_lo"], iv[0]["per_visit_hi"]) == (2.5, 3.0) and iv[0]["status"] == "estimate"
    assert iv[1]["elements_per_tip"] == [8, 9] and iv[1]["k_visits"] == 4 and (iv[1]["per_visit_lo"], iv[1]["per_visit_hi"]) == (2.0, 2.25)
    d = r["per_robot"]["A"]["delivered_per_visit"]
    assert d["k_visits"] == 6 and d["status"] == "estimate" and d["per_visit_lo"] == round(13 / 6, 2)


def test_shared_interval_is_never_split():
    r = S.level1(_l0({"A": [5, 10], "B": [12]}), tl(20))
    iv = r["alliances"]["red"]["intervals"][0]
    assert iv["kind"] == "shared" and iv["split"] is None and "per_visit_lo" not in iv
    assert r["per_robot"]["A"]["delivered_per_visit"] is None and r["per_robot"]["A"]["reason_none"]


def test_multi_tip_jump_and_counter_drop_are_not_guessed():
    t = [S.TipChange("red", 2, 20.0, "test_synthetic"), S.TipChange("red", 1, 30.0, "test_synthetic")]
    r = S.level1(_l0({"A": [5]}), t)
    assert r["alliances"]["red"]["intervals"][0]["kind"] == "unresolved"
    assert any("fell" in f for f in r["flags"])


def test_no_visit_interval_and_open_interval_in_live():
    r = S.level1(_l0({"A": [50]}), tl(20), now_t=60.0)
    assert r["alliances"]["red"]["intervals"][0]["kind"] == "no_visit"
    assert r["alliances"]["red"]["open_interval"]["visits"] == {"A": 1}


def test_tip_source_must_be_known():
    with pytest.raises(ValueError):
        S.TipChange("red", 1, 1.0, "guess")


# ---- Golden match CNHAQ1-Q007

def _golden():
    doc = json.loads((DATA / "golden_q007" / "tracks.json").read_text())
    m = FSM.find_match(DATA / "ftcscout" / "CNHAQ1.json", 7)
    # FTCScout has TIP counts, not times. Times here are SYNTHETIC (AUTO tips at 25 s, TELEOP tips evenly spread).
    timeline = []
    for al, c in FSM.tip_counts(m).items():
        n = 0
        for _ in range(c["auto"]):
            n += 1; timeline.append(S.TipChange(al, n, 25.0, "test_synthetic"))
        for i in range(c["teleop"]):
            n += 1; timeline.append(S.TipChange(al, n, 38 + (i + 1) * 120 / (c["teleop"] + 1), "test_synthetic"))
    return doc, m, timeline


def test_golden_leave_park_vs_ftcscout_every_robot():
    doc, m, timeline = _golden()
    ms = S.match_stats(doc, timeline, match_id="CNHAQ1-Q007", ftcscout_match=m)
    assert ms["status"] == "final" and set(ms["robots"]) == {"16093", "21981", "23845", "36911"}
    rows = ms["leave_park_compare"]
    assert len(rows) == 12
    expect = {  # FTCScout per station (tests/data/ftcscout/CNHAQ1.json, Q-7): leave, auto park, teleop park
        "16093": (True, False, False), "21981": (True, True, True), "23845": (True, False, True), "36911": (True, True, True)}
    for r in rows:
        assert r["ftcscout"] == expect[r["team"]][("leave", "auto_park", "teleop_park").index(r["measure"])]
        assert r["verdict"] == "agree", r
    assert ms["robots"]["16093"]["leave_park"]["source"] == "FTCScout"


def test_golden_level0_matches_frozen_analytics_and_sources():
    doc, m, timeline = _golden()
    ms = S.match_stats(doc, timeline, match_id="CNHAQ1-Q007", ftcscout_match=m)
    ref = json.loads((Path.home() / "Desktop/beekeeper-data/golden/new_CNHAQ1-Q007/analytics.json").read_text()) \
        if (Path.home() / "Desktop/beekeeper-data/golden/new_CNHAQ1-Q007/analytics.json").exists() else None
    if ref:
        assert ms["robots"]["16093"]["distance_in"] == ref["per_robot"]["16093"]["path_length_in"]
    assert ms["robots"]["16093"]["distance_in"] == pytest.approx(1819.7)
    assert "estimate" in ms["flags"] and any("test_synthetic" in f for f in ms["flags"])
    for r in ms["robots"].values():
        assert "final" in r["source"] and "test_synthetic" in r["source"]
    # FTCScout TIP counts (5 red, 7 blue) equal the timeline's counts
    assert len(ms["level1"]["red"]["tip_times"]) == 5 and len(ms["level1"]["blue"]["tip_times"]) == 7


def test_golden_live_update_is_provisional_and_cheap():
    doc, _, timeline = _golden()
    ts = []
    for now in (30.0, 60.0, 90.0, 120.0, 158.0):
        so_far = [c for c in timeline if c.match_t <= now]
        t0 = time.perf_counter()
        r = S.live_update(doc, so_far, now, match_id="CNHAQ1-Q007")
        ts.append((time.perf_counter() - t0) * 1000)
        assert r["status"] == "live_provisional" and r["source"]["tracks"] == "provisional" and r["as_of_t"] == now
    print("live_update ms:", [round(x) for x in ts])
    assert max(ts) < 1500  # budget: called every 2 s


def test_live_update_never_returns_final_even_for_final_tracks():
    doc, _, timeline = _golden()
    assert "provisional" not in doc
    assert S.live_update(doc, timeline, 100.0, match_id="x")["status"] == "live_provisional"
    assert S.match_stats(dict(doc, provisional=True), timeline, match_id="x")["status"] == "live_provisional"


# ---- FTCScout reader

def test_ftcscout_reader_and_station_mapping_fault():
    m = FSM.find_match(DATA / "ftcscout" / "CNHAQ1.json", 7)
    truth = FSM.per_station(m)
    assert truth["36911"]["auto_park"] is True and truth["23845"]["auto_park"] is False  # blue station One = 36911
    with pytest.raises(KeyError):
        FSM.find_match(DATA / "ftcscout" / "CNHAQ1.json", 999)
    rows = FSM.compare_leave_park({"36911": {"leave": True, "auto_park": False, "teleop_park": None}}, {"36911": truth["36911"]})
    v = {r["measure"]: r["verdict"] for r in rows}
    assert v == {"leave": "agree", "auto_park": "disagree", "teleop_park": "tracks_manual"}


# ---- Event table

def _mini_stats(status, match_id="M1", leave=True):
    l0 = {"A": {"alliance": "red", "max_speed": {"p95_in_s": 30.0, "status": "floor_not_measured"}, "distance_in": 500.0, "still_time_s": 3.0,
                "zone_time_s": {"hive_range": 50.0, "loading_zone": 5.0}, "hive_visits": {"n": 4}, "auto_path": {"path_in": 80.0},
                "leave_park": {"leave": leave, "auto_park": False, "teleop_park": False, "source": "tracks"},
                "level1": {"delivered_per_visit": {"per_visit_lo": 2.0, "per_visit_hi": 3.0, "k_visits": 2}}}}
    return {"match_id": match_id, "status": status, "robots": l0, "meta": {"view": "v1", "resolution": "1280x720", "track_hz": 10.0},
            "source": {"tracks": "final" if status == "final" else "provisional", "tip": "overlay", "leave_park": "tracks"}, "flags": []}


def test_wilson_known_values():
    lo, hi = ET.wilson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.278, abs=0.001)
    lo, hi = ET.wilson(5, 10)
    assert (lo, hi) == pytest.approx((0.237, 0.763), abs=0.001)


def test_small_n_gives_median_and_range_no_mean():
    s = ET.summarize([1.0, 5.0, 3.0])
    assert s == {"n": 3, "median": 3.0, "min": 1.0, "max": 5.0}
    assert "mean" in ET.summarize([1, 2, 3, 4, 5])


def test_provisional_row_never_enters_the_event_table_as_final(tmp_path):
    stats = [_mini_stats("final", "M1"), _mini_stats("live_provisional", "M2", leave=False)]
    tab = ET.write_event_table(stats, tmp_path)
    t = tab["teams"][0]
    assert t["n_final"] == 1 and t["n_provisional"] == 1 and t["matches"] == ["M1"]
    assert t["shares"]["leave"]["n"] == 1 and t["shares"]["leave"]["k"] == 1  # the provisional leave=False is not counted
    assert t["measures"]["distance_in"]["n"] == 1 and "provisional_excluded" in t["flags"]
    assert "M2" not in (tmp_path / "event_table.csv").read_text()
    html = (tmp_path / "event_table.html").read_text()
    assert "http" not in html.replace("<!doctype", "") and "<script" not in html
    # a provisional-only team has n_final 0 and no measures
    only = ET.build_table([_mini_stats("live_provisional", "M3")])["teams"][0]
    assert only["n_final"] == 0 and only["measures"]["distance_in"]["n"] == 0 and only["delivered_per_visit"] is None


def test_final_replaces_provisional_of_same_match_and_no_tmp_left(tmp_path):
    tab = ET.write_event_table([_mini_stats("live_provisional", "M1", leave=False), _mini_stats("final", "M1")], tmp_path)
    assert tab["teams"][0]["n_final"] == 1 and tab["teams"][0]["n_provisional"] == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["event_table.csv", "event_table.html"]


def test_golden_event_table(tmp_path):
    doc, m, timeline = _golden()
    final = S.match_stats(doc, timeline, match_id="CNHAQ1-Q007", ftcscout_match=m, meta={"view": "CNHAQ1_2026-11-28_view1", "resolution": "1280x720"})
    live = S.live_update(doc, timeline, 90.0, match_id="CNHAQ1-Q008")
    tab = ET.write_event_table([final, live], tmp_path)
    assert [t["team"] for t in tab["teams"]] == ["16093", "21981", "23845", "36911"]
    assert all(t["n_final"] == 1 and t["n_provisional"] == 1 and t["shares"]["leave"]["n_ftcscout"] == 1 for t in tab["teams"])
    assert tab["teams"][0]["delivered_per_visit"]["status"] == "estimate"


# ---- dead robot under the HIVE (scouting plan edge case): still for more than 10 s is not a visit

def moving_in_range(t0, n, step=0.1):
    """Robot circling inside the HIVE range at about 40 in/s (above the 3 in/s still threshold)."""
    import math
    return [pt(t0 + i * step, HX + 8 * math.cos(0.5 * i), 8 * math.sin(0.5 * i)) for i in range(n)]


def test_still_threshold_is_the_frozen_one():
    assert S.STILL_SPEED_IN_S == 3.0 and S.DEAD_ROBOT_S == 10.0


def test_robot_still_under_hive_for_12_s_is_not_a_visit_but_10_s_still_run_is_kept():
    dead = [pt(50.0 + i * 0.1, HX, 0.0) for i in range(121)]        # 12.0 s without motion
    assert S.hive_visits(dead, HX) == []
    assert len(S.hive_visits(dead, HX, dead_s=None)) == 1             # without the rule the dead robot counts: the test can fail
    ok = [pt(50.0 + i * 0.1, HX, 0.0) for i in range(100)]          # 9.9 s still (shooting): a visit
    assert len(S.hive_visits(ok, HX)) == 1


def test_motion_then_death_keeps_only_the_moving_part():
    live = moving_in_range(40.0, 20)                                # 40.0-41.9 moving
    still = [pt(42.0 + i * 0.1, HX, 0.0) for i in range(150)]       # 15 s dead after
    v = S.hive_visits(live + still, HX)
    assert len(v) == 1 and v[0]["t1"] < 42.1 and v[0]["dur_s"] < 2.1
    assert S.hive_visits(live + still, HX, dead_s=None)[0]["dur_s"] > 10   # without the rule the dead 15 s count
