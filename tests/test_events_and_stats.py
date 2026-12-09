"""Unit tests for Stage 4A events/kinematics and Stage 5 credit rules + causal ridge OPR."""
from __future__ import annotations

import math
import numpy as np

from ftc_stats.events.detect_events import detect_leave_and_park, robot_kinematics, score_hive_flip_series
from ftc_stats.stats.metrics import credit_match, eval_e5_causal, fit_ridge_opr, wilson_ci


def test_leave_park_and_gimbal_kinematics() -> None:
    # Red 1001 drives across the HIVE at y=-30 (v_x = +30 in/s -> strong gimbal angular velocity!)
    # and ends AUTO parked in Red loading zone (-66, 36), then TELEOP at (0, 0).
    t_vals = np.linspace(0.0, 160.0, 321)
    track = []
    for t in t_vals:
        if t < 15.0:
            x, y = -63.0 + 4.0 * t, -30.0  # fast strafe across HIVE
        elif t <= 32.0:
            x, y = -66.0, 36.0  # Red loading zone -> AUTO PARK + LEAVE
        else:
            x, y = 0.0, 0.0  # dead stationary in center -> dead_time_s > 100 s
        track.append({"t": float(t), "team": "1001", "alliance": "red", "x_in": x, "y_in": y})

    lp = detect_leave_and_park({"1001": track})
    assert lp["1001"] == {"leave": True, "auto_park": True, "teleop_park": False}

    kin = robot_kinematics(track, alliance="red")
    # At closest pass x=-12.75, y=-30 (r=30 in), vx=4 in/s -> omega = 4/30 rad/s = ~7.6 deg/s
    assert kin["summary"]["gimbal_dps_max"] > 5.0
    assert kin["summary"]["dead_time_s"] > 100.0


def test_score_hive_flip_series_detects_tips_and_ignores_transient_flash() -> None:
    ts = [k * 0.1 for k in range(200)]  # 0..20 s
    base = np.full((48, 32), 60.0, dtype=np.float32)
    flipped = np.full((48, 32), 140.0, dtype=np.float32)
    seq = []
    for t in ts:
        if 4.9 <= t <= 5.0:  # 1-frame transient ball/ref flash -> MUST NOT trigger a TIP
            seq.append(np.full((48, 32), 200.0, dtype=np.float32))
        elif t < 10.0:
            seq.append(base)
        else:
            seq.append(flipped)  # sustained state flip at t=10.0 s!
    tips = score_hive_flip_series(ts, {"red": seq})
    assert len(tips["red"]) == 1
    assert abs(tips["red"][0]["t"] - 10.0) <= 0.3
    assert tips["red"][0]["phase"] == "auto"


def test_credit_match_reconciles_official_totals_with_prestaged_nectar_audit_f1() -> None:
    teams = {"red": ["1001", "1002"], "blue": ["2001", "2002"]}
    # Red gets 1 TIP (20 pts) + 1 leftover pollen (2 pts) = 22 HIVE pts.
    # Blue gets 0 TIPs -> 3 pre-staged NECTAR remain (6 unattributed pts) + 0 launches = 6 HIVE pts.
    tips = {"red": [{"t": 60.0, "alliance": "red", "phase": "teleop"}], "blue": []}
    launches = [
        {"t": 20.0, "team": "1001", "alliance": "red", "element": "pollen", "outcome": "scored", "confidence": "clear_single"},
        {"t": 40.0, "team": "1001", "alliance": "red", "element": "pollen", "outcome": "scored", "confidence": "clear_single"},
        {"t": 50.0, "team": "1002", "alliance": "red", "element": "nectar", "outcome": "scored", "confidence": "observed_ray"},
        {"t": 90.0, "team": "1001", "alliance": "red", "element": "pollen", "outcome": "scored", "confidence": "clear_single"},
    ]
    lp = {"1001": {"leave": True, "auto_park": False, "teleop_park": True},
          "1002": {"leave": False, "auto_park": False, "teleop_park": False},
          "2001": {"leave": False, "auto_park": False, "teleop_park": False},
          "2002": {"leave": False, "auto_park": False, "teleop_park": False}}
    res = credit_match(teams, tips, launches, lp)

    # Red official total = 3 (leave) + 5 (park) + 20 (tip) + 2 (leftover) = 30
    for rule in ("R0", "R1", "R2"):
        red_sum = res["credits"][rule]["1001"] + res["credits"][rule]["1002"] + res["alliance_unattributed_pts"]["red"]
        assert abs(red_sum - 30.0) < 0.05
        blue_sum = res["credits"][rule]["2001"] + res["credits"][rule]["2002"] + res["alliance_unattributed_pts"]["blue"]
        assert abs(blue_sum - 6.0) < 0.05  # 3 pre-staged NECTAR * 2 pts!

    # R1 gives 1001 2/3 of the TIP; R2 gives 1002 more because NECTAR weight=1.7 > 1.0
    assert res["credits"]["R1"]["1001"] > res["credits"]["R2"]["1001"]
    assert res["credits"]["R2"]["1002"] > res["credits"]["R1"]["1002"]
    lo, hi = wilson_ci(3, 3)
    assert 0.4 < lo < hi <= 1.0


def test_ridge_opr_and_causal_e5_audit_f2() -> None:
    # Underdetermined small-k system (4 teams, 2 matches) must not blow up with ridge lam=1.0.
    opr = fit_ridge_opr([(["A", "B"], 100.0), (["C", "D"], 40.0)], lam=1.0)
    assert opr["A"] > opr["C"] and math.isfinite(opr["A"])

    # Synthetic 6-match event where true strengths are A=60, B=40, C=20, D=10
    true_s = {"A": 60.0, "B": 40.0, "C": 20.0, "D": 10.0}
    pairs = [
        (["A", "B"], ["C", "D"]), (["A", "C"], ["B", "D"]), (["A", "D"], ["B", "C"]),
        (["A", "B"], ["C", "D"]), (["A", "C"], ["B", "D"]), (["A", "D"], ["B", "C"]),
    ]
    matches = [
        {
            "red": r, "blue": b,
            "official": {"red": sum(true_s[t] for t in r), "blue": sum(true_s[t] for t in b)},
            "video_pts": {t: true_s[t] for t in r + b},
        }
        for r, b in pairs
    ]
    e5 = eval_e5_causal(matches, k=2, lam=1.0)
    assert e5["n_test_alliances"] == 8
    assert e5["video_mae"] == 0.0
    assert e5["opr_mae"] is not None and e5["opr_mae"] > 0.0  # ridge shrinks small-k OPR slightly
