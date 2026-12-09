"""Stage 5: Raw counts, Wilson CIs, BIOBUZZ credit rules (R0–R3, audit F1), and causal ridge OPR (audit F2)."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from ftc_stats.field.project_game import load_game_3d


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for binomial rate k / n."""
    if n <= 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def credit_match(
    teams: dict[str, list[str]],
    tips: dict[str, list[dict]],
    launches: list[dict],
    leave_park: dict[str, dict],
    *,
    game: dict | None = None,
) -> dict:
    """Compute raw per-robot stats + R0/R1/R2/R3 credited points + unattributed pre-staged NECTAR (audit F1).

    launches: list of {"t": float, "team": str, "alliance": "red"|"blue",
                       "element": "pollen"|"nectar", "outcome": "scored"|"missed",
                       "confidence": "observed_ray"|"clear_single"|"timing_only"|"ambiguous"}
    """
    g = game if game is not None else load_game_3d()
    pts_cfg = g["scoring_points"]
    w_nectar = float(g["elements"]["nectar_relative_weight_est"])
    pre_staged = int(g["hive"]["pre_staged_nectar_per_hive"])

    team_alliance = {str(tm): al for al in ("red", "blue") for tm in teams.get(al, [])}
    all_teams = list(team_alliance)

    # Raw counts per robot
    raw: dict[str, dict] = {}
    for tm in all_teams:
        lp = leave_park.get(tm, {})
        mine = [ev for ev in launches if str(ev.get("team")) == tm]
        scored = [ev for ev in mine if ev.get("outcome") == "scored"]
        amb = [ev for ev in scored if ev.get("confidence") == "ambiguous"]
        ci = wilson_ci(len(scored), len(mine))
        raw[tm] = {
            "alliance": team_alliance[tm],
            "launches_attempted": len(mine),
            "launches_landed": len(scored),
            "accuracy": round(len(scored) / len(mine), 4) if mine else None,
            "accuracy_ci95": [round(ci[0], 4), round(ci[1], 4)] if mine else None,
            "ambiguous_share": round(len(amb) / len(scored), 4) if scored else 0.0,
            "leave": lp.get("leave", False),
            "auto_park": lp.get("auto_park", False),
            "teleop_park": lp.get("teleop_park", False),
            # None = not decided (robot hidden; detect_leave_and_park status manual): no points, listed here
            "manual": [k for k in ("leave", "auto_park", "teleop_park") if lp.get(k, False) is None],
        }

    # Base direct points (LEAVE + AUTO PARK + TELEOP PARK)
    credits = {rule: {tm: 0.0 for tm in all_teams} for rule in ("R0", "R1", "R2", "R3")}
    for tm, r in raw.items():
        base = (
            (pts_cfg["leave_auto"] if r["leave"] else 0.0)
            + (pts_cfg["park_auto"] if r["auto_park"] else 0.0)
            + (pts_cfg["park_teleop"] if r["teleop_park"] else 0.0)
        )
        for rule in credits:
            credits[rule][tm] += base

    # HIVE TIP & leftover CELL credit per alliance (accounting for 3 pre-staged NECTAR: audit F1)
    unattributed_pts = {"red": 0.0, "blue": 0.0}
    tip_val = float(pts_cfg["hive_tip"])
    cell_val = float(pts_cfg["cell_remaining_element"])

    for al in ("red", "blue"):
        al_teams = [str(tm) for tm in teams.get(al, [])]
        if not al_teams:
            continue
        al_tips = sorted(tips.get(al, []), key=lambda x: x["t"])
        hits = sorted(
            [ev for ev in launches if ev.get("alliance") == al and ev.get("outcome") == "scored" and str(ev.get("team")) in team_alliance],
            key=lambda x: x["t"],
        )

        # If 0 TIPs happened, the 3 pre-staged NECTAR remain in the upward CELL -> 6 alliance-level points.
        if not al_tips:
            unattributed_pts[al] += pre_staged * cell_val

        # R0: equal split of TIPs + leftover hits; R1: count share; R2: weight share
        prev_t = -1.0
        for tip in al_tips:
            t_tip = float(tip["t"])
            window = [h for h in hits if prev_t < h["t"] <= t_tip]
            for tm in al_teams:
                credits["R0"][tm] += tip_val / len(al_teams)
            if window:
                cnt_by_t = defaultdict(float)
                wt_by_t = defaultdict(float)
                for h in window:
                    tm = str(h["team"])
                    cnt_by_t[tm] += 1.0
                    wt_by_t[tm] += w_nectar if h.get("element") == "nectar" else 1.0
                tot_c = sum(cnt_by_t.values())
                tot_w = sum(wt_by_t.values())
                for tm, c in cnt_by_t.items():
                    credits["R1"][tm] += tip_val * (c / tot_c)
                for tm, w in wt_by_t.items():
                    credits["R2"][tm] += tip_val * (w / tot_w)
            else:
                # No robot launches observed in this tip window -> fall back to equal split and flag
                for tm in al_teams:
                    credits["R1"][tm] += tip_val / len(al_teams)
                    credits["R2"][tm] += tip_val / len(al_teams)
            prev_t = t_tip

        # Remaining robot-scored elements in the cell after the last TIP (2 pts each)
        leftover = [h for h in hits if h["t"] > prev_t]
        for h in leftover:
            tm = str(h["team"])
            for rule in ("R0", "R1", "R2"):
                credits[rule][tm] += cell_val

        # R3: points-per-element (values every landed element proportionally to weight; 8 pollen eq = 20 pts)
        pts_per_pollen = tip_val / 8.0
        for h in hits:
            tm = str(h["team"])
            w = w_nectar if h.get("element") == "nectar" else 1.0
            credits["R3"][tm] += pts_per_pollen * w

    rounded_credits = {rule: {tm: round(v, 2) for tm, v in vals.items()} for rule, vals in credits.items()}
    return {
        "raw": raw,
        "credits": rounded_credits,
        "alliance_unattributed_pts": {al: round(v, 2) for al, v in unattributed_pts.items()},
    }


def fit_ridge_opr(alliance_rows: list[tuple[list[str], float]], *, lam: float = 1.0) -> dict[str, float]:
    """Ridge-regularized OPR (audit F2): solves (M^T M + lam I) x = M^T y cleanly even at small k=2."""
    if not alliance_rows:
        return {}
    teams = sorted({str(tm) for tms, _ in alliance_rows for tm in tms})
    idx = {tm: i for i, tm in enumerate(teams)}
    M = np.zeros((len(alliance_rows), len(teams)), dtype=np.float64)
    y = np.zeros(len(alliance_rows), dtype=np.float64)
    for r, (tms, score) in enumerate(alliance_rows):
        for tm in tms:
            M[r, idx[str(tm)]] = 1.0
        y[r] = float(score)
    A = M.T @ M + lam * np.eye(len(teams))
    x = np.linalg.solve(A, M.T @ y)
    return {tm: float(x[i]) for i, tm in enumerate(teams)}


def eval_e5_causal(
    ordered_matches: list[dict],
    *,
    rule: str = "R2",
    k: int = 2,
    lam: float = 1.0,
) -> dict:
    """Strict causal E5 evaluation: predict later-match alliance totals using only earlier matches.

    Each match in `ordered_matches` (sorted chronologically):
      {"red": [t1, t2], "blue": [t3, t4], "official": {"red": float, "blue": float},
       "video_pts": {team: float}}   (from `credit_match(...)[rule]`)

    A test alliance is scored once BOTH teams have played >= k prior matches.
    """
    seen_rows: list[tuple[list[str], float]] = []
    video_hist: dict[str, list[float]] = defaultdict(list)
    opr_errs: list[float] = []
    vid_errs: list[float] = []
    comb_errs: list[float] = []

    for m in ordered_matches:
        # Evaluate BEFORE adding this match to history (strict causal cutoff, audit F2).
        opr = fit_ridge_opr(seen_rows, lam=lam) if seen_rows else {}
        for al in ("red", "blue"):
            tms = [str(t) for t in m[al]]
            if all(len(video_hist[t]) >= k for t in tms) and all(t in opr for t in tms):
                y_true = float(m["official"][al])
                p_opr = sum(opr[t] for t in tms)
                p_vid = sum(float(np.mean(video_hist[t])) for t in tms)
                p_comb = 0.5 * (p_opr + p_vid)
                opr_errs.append(abs(p_opr - y_true))
                vid_errs.append(abs(p_vid - y_true))
                comb_errs.append(abs(p_comb - y_true))

        # Now update history with this match
        for al in ("red", "blue"):
            tms = [str(t) for t in m[al]]
            seen_rows.append((tms, float(m["official"][al])))
            for t in tms:
                if t in m["video_pts"]:
                    video_hist[t].append(float(m["video_pts"][t]))

    def _mae(xs: list[float]) -> float | None:
        return round(float(np.mean(xs)), 2) if xs else None

    return {
        "k": k,
        "rule": rule,
        "n_test_alliances": len(opr_errs),
        "opr_mae": _mae(opr_errs),
        "video_mae": _mae(vid_errs),
        "combined_mae": _mae(comb_errs),
    }
