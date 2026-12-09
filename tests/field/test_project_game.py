"""Tests for 3D BIOBUZZ game-structure projection (HIVE, entry ROIs, LOADING ZONE)."""
from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from ftc_stats.field.params import load_refs
from ftc_stats.field.project_game import in_loading_zone, project_game_rois
from ftc_stats.field.register import prepare_ref, register_plate

TEST_PLATE = Path(__file__).resolve().parents[1] / "data" / "field" / "CNSHQ1_Q003.png"


@pytest.fixture(scope="module")
def cnshq1_q003_cam(P):
    refs = [prepare_ref(r, P) for r in load_refs() if r["day"] == "2026-11-14"]
    plate = cv2.imread(str(TEST_PLATE))
    res = register_plate(plate, refs, (0, 170), P)
    assert res["status"] == "ok" and res.get("camera") is not None
    return res["camera"]["params"]


def test_project_game_rois_golden_shanghai(cnshq1_q003_cam) -> None:
    out = project_game_rois(cnshq1_q003_cam, img_shape=(720, 1280), overlay_band=(0, 170))
    hr, hb = out["hive_rois"]["red"], out["hive_rois"]["blue"]
    er, eb = out["entry_rois"]["red"], out["entry_rois"]["blue"]
    assert hr is not None and hb is not None and er is not None and eb is not None

    # Red HIVE is left of Blue HIVE, non-overlapping in X, inside the central field view.
    assert 480 <= hr[0] < hr[2] <= hb[0] < hb[2] <= 800
    # Top overlay band [0, 170) must clip entry_rois so y0 never enters the scoreboard bar.
    assert er[1] >= 170 and eb[1] >= 170
    assert er[3] < hr[3] and eb[3] < hb[3]
    # Pivot crossbar sits horizontally between the two HIVE bottoms and tops.
    piv = out["pivot_line_px"]
    assert piv[0][0] < piv[1][0]
    assert hr[1] < piv[0][1] < hr[3]


def test_alliance_left_blue_swaps_hive_and_loading_zones(cnshq1_q003_cam) -> None:
    r_left = project_game_rois(cnshq1_q003_cam, overlay_band=(0, 170), alliance_left="red")
    b_left = project_game_rois(cnshq1_q003_cam, overlay_band=(0, 170), alliance_left="blue")
    assert r_left["hive_rois"]["red"] == b_left["hive_rois"]["blue"]
    assert r_left["hive_rois"]["blue"] == b_left["hive_rois"]["red"]
    assert r_left["entry_rois"]["red"] == b_left["entry_rois"]["blue"]


def test_in_loading_zone_park_checks() -> None:
    # Center of Red loading zone ([-72, -61] x [24.5, 47.5])
    assert in_loading_zone(-66.0, 36.0, "red")
    # Robot 8 in outside the red loading zone edge (-61 + 8 = -53): 18x18 box overlaps by 1 in -> PARK
    assert in_loading_zone(-53.0, 36.0, "red", robot_half_in=9.0)
    # Center of field -> not parked
    assert not in_loading_zone(0.0, 0.0, "red")
    assert not in_loading_zone(0.0, 0.0, "blue")
    # Flipped venue (Blue on left): (-66, 36) is Blue's loading zone (180-deg rotation flips both X and Y)
    assert in_loading_zone(-66.0, 36.0, "blue", alliance_left="blue")
    assert not in_loading_zone(-66.0, 36.0, "red", alliance_left="blue")
