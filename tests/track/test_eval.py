"""Tests for strict 1-to-1 IoU detector & tracker scorers (audit D2/D3 guards)."""
from __future__ import annotations

from ftc_stats.track.eval import eval_detector, eval_tracks


def test_eval_detector_penalizes_duplicates_and_tracks_min_robot_recall() -> None:
    gt = {
        "0": [
            {"team": "1001", "box": [0, 0, 100, 100]},
            {"team": "1002", "box": [200, 0, 300, 100]},
        ],
        "1": [
            {"team": "1001", "box": [0, 0, 100, 100]},
            {"team": "1002", "box": [200, 0, 300, 100]},
        ],
    }
    # Duplicate boxes on team 1001 + total miss on team 1002 -> duplicate must count as FP (audit D2)
    # and min_robot_recall must expose 1002 = 0.0.
    preds = {
        "0": [
            {"box": [2, 2, 98, 98], "conf": 0.9},
            {"box": [4, 4, 96, 96], "conf": 0.85},  # duplicate!
        ],
        "1": [
            {"box": [0, 0, 100, 100], "conf": 0.9},
        ],
    }
    res = eval_detector(gt, preds, iou_thr=0.5, conf_thr=0.35)
    assert res["tp"] == 2 and res["fp"] == 1 and res["fn"] == 2
    assert res["per_robot_recall"] == {"1001": 1.0, "1002": 0.0}
    assert res["min_robot_recall"] == 0.0


def test_eval_tracks_detects_swaps_without_t0_renaming() -> None:
    gt = {
        "0.0": [
            {"team": "1001", "box": [0, 0, 100, 100]},
            {"team": "1002", "box": [200, 0, 300, 100]},
        ],
        "5.0": [
            {"team": "1001", "box": [0, 0, 100, 100]},
            {"team": "1002", "box": [200, 0, 300, 100]},
        ],
    }
    # Frame 0 right, Frame 5 swapped -> 2 correct, 2 wrong, 2 id_switches
    preds = {
        "0.0": [
            {"team": "1001", "box": [0, 0, 100, 100]},
            {"team": "1002", "box": [200, 0, 300, 100]},
        ],
        "5.0": [
            {"team": "1002", "box": [0, 0, 100, 100]},
            {"team": "1001", "box": [200, 0, 300, 100]},
        ],
    }
    res = eval_tracks(gt, preds, iou_thr=0.5)
    assert res["correct_id"] == 2 and res["wrong_id"] == 2 and res["missed"] == 0
    assert res["identity_acc"] == 0.5 and res["wrong_team_rate"] == 0.5
    assert res["id_switches"] == 2

    # Fault case: permanently swapped from t=0 must score 0.0 (audit D3: never rename tracks from t=0)
    preds_swapped_all = {
        "0.0": preds["5.0"],
        "5.0": preds["5.0"],
    }
    res2 = eval_tracks(gt, preds_swapped_all, iou_thr=0.5)
    assert res2["identity_acc"] == 0.0 and res2["wrong_id"] == 4
