"""Ported from the archive's tests/test_field.py (main branch): geometry cases. Every test fails if H is replaced by identity.

Not ported: test_check_marks_pass_and_fail_thresholds (the archive's check-marks tool, evaluate_check_marks,
was dropped from the port).
"""
import json

import cv2
import numpy as np
import pytest

from ftc_stats.field.geometry import check_field_homography, load, to_field, to_image

SRC_CORNERS = np.array([[448, 412], [878, 412], [1255, 712], [26, 712]], dtype=np.float64)
DST_CORNERS = np.array([[-72, 72], [72, 72], [72, -72], [-72, -72]], dtype=np.float64)
TOP = (170, None)  # archive OVERLAY_ROWS rows allowed: bar at the top


def sample_h() -> np.ndarray:
    H, _ = cv2.findHomography(SRC_CORNERS, DST_CORNERS, 0)
    return H


def test_to_field_and_to_image_roundtrip_and_non_identity():
    H = sample_h()
    fld = to_field(H, SRC_CORNERS)
    assert np.allclose(fld, DST_CORNERS, atol=1e-2)
    assert not np.allclose(fld, SRC_CORNERS, atol=1.0)
    pt = to_field(H, [640.0, 550.0])
    assert pt.shape == (2,)
    assert np.allclose(to_image(H, pt), [640.0, 550.0], atol=1e-3)


def test_load_reads_valid_and_rejects_failed(tmp_path):
    H = sample_h()
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"ok": True, "H": H.tolist()}))
    assert np.allclose(load(good), H)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"ok": False, "reason": "few inliers", "H": None}))
    with pytest.raises(ValueError, match="not ok"):
        load(bad)


def test_check_field_homography_rejects_broken_transforms():
    H = sample_h()
    assert check_field_homography(H, (720, 1280), TOP) is None
    assert check_field_homography(np.eye(3), (720, 1280), TOP) is not None
    H_flip, _ = cv2.findHomography(SRC_CORNERS[[1, 0, 3, 2]], DST_CORNERS, 0)
    assert check_field_homography(H_flip, (720, 1280), TOP) is not None
    squeezed = np.array([[600, 412], [650, 412], [660, 712], [590, 712]], dtype=np.float64)
    H_sq, _ = cv2.findHomography(squeezed, DST_CORNERS, 0)
    assert check_field_homography(H_sq, (720, 1280), TOP) is not None


def test_fit_h_requires_four_points():
    from ftc_stats.field.fit_marks import fit_h
    with pytest.raises(ValueError):
        fit_h([{"img": [0, 0], "field": [0, 0]}] * 3)


def test_far_edge_in_overlay_depends_on_the_band():
    """Far edge at y~100: inside a top bar (rows 0-170), fine under a bottom bar. Fails if rows are ignored."""
    src = np.array([[448, 100], [878, 100], [1255, 712], [26, 712]], dtype=np.float64)
    H, _ = cv2.findHomography(src, DST_CORNERS, 0)
    assert "far edge inside overlay" in (check_field_homography(H, (720, 1280), (170, None)) or "")
    assert check_field_homography(H, (720, 1280), (0, 550)) is None
