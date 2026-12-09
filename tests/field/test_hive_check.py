"""HIVE axle check in marking (Allen, 2026-12-02: feet at 0 and the central axis)."""
import json
from pathlib import Path

import numpy as np

from ftc_stats.field.marked import AXIS_CHECK, BEAM_LABELS, BEAM_Y_IN, BEAM_Z_IN, AXIS_OF, MIN_POINTS, PIVOT_Z_IN, Session, camera_for_floor_h, hive_check, split_clicks
from ftc_stats.field.project_game import project_points_3d

REF = json.loads(Path("data/field/refs.json").read_text())["refs"][0]  # CNSHQ1 2026-11-14 fieldA, marked
CAM = camera_for_floor_h(np.array(REF["H"]), (720, 1280))["params"]


def test_pivot_height_comes_from_game_data():
    assert PIVOT_Z_IN == json.loads(Path("data/field/game_3d.json").read_text())["hive"]["pivot_z_in"]
    assert all(xyz[2] == PIVOT_Z_IN and xyz[1] == 0.0 for _, xyz in AXIS_CHECK)


def test_exact_click_gives_zero_error():
    clicks = {l: tuple(project_points_3d(CAM, [xyz])[0]) for l, xyz in AXIS_CHECK}
    r = hive_check(CAM, clicks)
    assert r["max_err_px"] < 0.11 and r["max_err_in_height"] < 0.05


def test_offset_click_is_reported():
    """Fault case: a click 10 px below the projection must show as 10 px and a height error of some inches."""
    x, y = project_points_3d(CAM, [AXIS_OF["pivot_mid"]])[0]
    r = hive_check(CAM, {"pivot_mid": (x, y + 10.0)})
    assert abs(r["max_err_px"] - 10.0) < 0.11 and r["max_err_in_height"] > 0.5


def test_no_clicks_or_no_camera_gives_none():
    assert hive_check(CAM, {}) is None and hive_check(None, {"pivot_mid": (1.0, 2.0)}) is None


def test_axle_clicks_do_not_count_toward_the_floor_minimum():
    s = Session()
    assert s.labels[-3:] == BEAM_LABELS
    s.clicks = {l: (1.0, 1.0) for l in AXIS_OF}
    s.clicks.update({l: (1.0, 1.0) for l in s.labels[:MIN_POINTS - 1]})
    assert not s.ready
    floor, axis = split_clicks(s.clicks)
    assert set(axis) == set(AXIS_OF) and len(floor) == MIN_POINTS - 1


def test_drag_moves_only_the_picked_point():
    from ftc_stats.field.marked import Session
    s = Session(labels=["far_L", "far_R", "L_0"])
    s.place((100, 100)); s.place((300, 100))
    assert s.nearest((104, 103), 10) == "far_L"
    assert s.nearest((150, 150), 10) is None  # fault case: far from every point picks nothing
    s.move("far_L", (110, 120))
    assert s.clicks == {"far_L": (110.0, 120.0), "far_R": (300.0, 100.0)} and s.label == "L_0"


def test_beam_point_is_free_along_the_crossbar_and_its_height_counts():
    for x in (-9.0, 1.5, 11.0):
        at = project_points_3d(CAM, [[x, BEAM_Y_IN, BEAM_Z_IN]])[0]
        assert hive_check(CAM, {"beam_2": tuple(at)})["max_err_px"] < 0.2
        r = hive_check(CAM, {"beam_2": tuple(project_points_3d(CAM, [[x, BEAM_Y_IN, BEAM_Z_IN + 3.0]])[0])})
        assert 2.5 < r["max_err_in_height"] < 3.5  # fault case: 3 in too high is reported as such
