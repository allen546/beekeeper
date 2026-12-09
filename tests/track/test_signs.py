"""Unit tests for Stage 3b closed-set CTC ROBOT SIGN reader (time-based selection, CTC math, no C6 double-counting)."""
from __future__ import annotations

import numpy as np

from ftc_stats.track.signs import (
    CTC_ACCEPT,
    MAX_TEAM_LL,
    aggregate_reads,
    ctc_logp,
    preselect_times,
    sign_patch_alliance_scores,
)


def test_ctc_logp_prefers_true_sequence() -> None:
    # Alphabet: 0=blank, 1='1', 2='2', 3='3'. Timesteps spell "1 2 3".
    probs = np.full((6, 4), 0.01)
    probs[0, 1] = 0.97
    probs[1, 0] = 0.97
    probs[2, 2] = 0.97
    probs[3, 0] = 0.97
    probs[4, 3] = 0.97
    probs[5, 0] = 0.97
    probs /= probs.sum(axis=1, keepdims=True)
    logp = np.log(probs)

    lp_true = ctc_logp(logp, [1, 2, 3])
    lp_wrong = ctc_logp(logp, [1, 3, 2])
    assert lp_true > -0.3
    assert lp_true - lp_wrong > 5.0


def test_sign_patch_alliance_scores_distinguish_red_and_blue() -> None:
    red_patch = np.zeros((30, 60, 3), dtype=np.uint8)
    red_patch[:, :] = (20, 20, 220)  # BGR red
    blue_patch = np.zeros((30, 60, 3), dtype=np.uint8)
    blue_patch[:, :] = (220, 40, 20)  # BGR blue

    rf, bf = sign_patch_alliance_scores(red_patch)
    assert rf > 0.9 and bf < 0.05
    rf2, bf2 = sign_patch_alliance_scores(blue_patch)
    assert bf2 > 0.9 and rf2 < 0.05


def test_aggregate_reads_respects_margin_and_bounds() -> None:
    teams = ["1001", "1002", "2001", "2002"]
    # Margin below CTC_ACCEPT -> rejected (None)
    weak = [{"1001": 0.0, "1002": -(CTC_ACCEPT - 0.5), "2001": -5.0, "2002": -5.0}]
    assert aggregate_reads(weak, teams) is None

    # Strong consensus across 3 frames -> bounded to [-MAX_TEAM_LL, +MAX_TEAM_LL]
    strong = [{"1001": 0.0, "1002": -6.0, "2001": -8.0, "2002": -8.0}] * 3
    ll = aggregate_reads(strong, teams)
    assert ll is not None
    assert ll["1001"] == MAX_TEAM_LL
    assert ll["1002"] == -MAX_TEAM_LL
    assert set(ll.keys()) == set(teams)


def test_preselect_times_enforces_time_spacing() -> None:
    obs = [{"t": k * 0.08, "box": [100, 100, 200, 200], "fx": 0.0, "fy": 0.0, "conf": 0.9} for k in range(30)]
    chosen = preselect_times(obs, max_cands=5, min_dt_s=0.30)
    assert len(chosen) == 5
    chosen_s = sorted(chosen)
    assert all(b - a >= 0.299 for a, b in zip(chosen_s, chosen_s[1:]))
