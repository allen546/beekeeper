"""Ported from the archive's tests/test_field.py (main branch): registration, line refinement and camera cases,
with the overlay rows and constants passed explicitly, plus tests that the overlay band is honoured at the bottom."""
import cv2
import numpy as np
import pytest

from ftc_stats.field.camera import camera_matrix, camera_to_h
from ftc_stats.field.edges import find_near_rail, find_wall_edges
from ftc_stats.field.geometry import FIELD_HALF, to_field, to_image
from ftc_stats.field.refine import refine_homography_lines
from ftc_stats.field.register import build_field_mask, make_sift, register_clip_plate, register_to_ref, select_refs

from .test_geometry import DST_CORNERS, SRC_CORNERS, sample_h

TOP, BOTTOM = (170, None), (0, 550)


def bar(img, rows):
    """Fake scoreboard: fill the excluded rows (top: rows[0] rows; bottom: from rows[1])."""
    img = img.copy()
    if rows == TOP:
        img[:170] = 30
    else:
        img[550:] = 30
    return img


def textured_plate(H, rows=TOP):
    rng = np.random.default_rng(42)
    tex = rng.integers(125, 185, (600, 600, 3), dtype=np.uint8)
    for k in range(100, 600, 100):
        cv2.line(tex, (k, 0), (k, 600), (110, 110, 110), 2)
        cv2.line(tex, (0, k), (600, k), (110, 110, 110), 2)
    S = np.array([[2 * FIELD_HALF / 600.0, 0, -FIELD_HALF], [0, -2 * FIELD_HALF / 600.0, FIELD_HALF], [0, 0, 1.0]])
    img = cv2.warpPerspective(tex, np.linalg.inv(H) @ S, (1280, 720), borderValue=(30, 30, 30))
    return bar(img, rows)


def prepared_ref(P, H_ref, rows=TOP):
    ref_bgr = textured_plate(H_ref, rows)
    gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    mask = build_field_mask(H_ref, gray.shape, rows, P)
    sift = make_sift(P)
    kp, desc = sift.detectAndCompute(gray, mask)
    return ref_bgr, {"name": "synthetic_ref", "H": H_ref, "gray": gray, "mask": mask, "kp": kp, "desc": desc}, sift


def test_register_to_ref_recovers_shifted_view_and_rejects_other_venue(P):
    H_ref = sample_h()
    ref_bgr, ref_data, sift = prepared_ref(P, H_ref)
    M_shift = np.array([[1.0, 0.0, 18.0], [0.0, 1.0, -10.0], [0.0, 0.0, 1.0]])
    clip_bgr = cv2.warpPerspective(ref_bgr, M_shift, (1280, 720))
    clip_bgr[:170, :] = 200
    cv2.rectangle(clip_bgr, (0, 170), (220, 650), (0, 255, 255), -1)  # fake crowd on left
    clip_gray = cv2.cvtColor(clip_bgr, cv2.COLOR_BGR2GRAY)
    res = register_to_ref(clip_gray, ref_data, sift, TOP, P, use_ecc=True)
    assert res["ok"] is True, res
    assert res["final"] is True and res["ecc_cc"] >= P.final_min_ecc_cc
    est_fld = to_field(np.array(res["H"]), [658.0, 510.0])
    true_fld = to_field(H_ref, [640.0, 520.0])
    assert np.linalg.norm(est_fld - true_fld) < 1.0
    other_venue = np.random.default_rng(7).integers(0, 255, (720, 1280), dtype=np.uint8)
    fail_res = register_to_ref(other_venue, ref_data, sift, TOP, P, use_ecc=True)
    assert fail_res["ok"] is False and fail_res["H"] is None and fail_res["reason"]


def test_register_to_ref_with_bar_at_the_bottom(P):
    H_ref = sample_h()
    ref_bgr, ref_data, sift = prepared_ref(P, H_ref, BOTTOM)
    M_shift = np.array([[1.0, 0.0, 18.0], [0.0, 1.0, -10.0], [0.0, 0.0, 1.0]])
    clip_bgr = cv2.warpPerspective(ref_bgr, M_shift, (1280, 720))
    clip_bgr[550:, :] = np.random.default_rng(3).integers(0, 255, (170, 1280, 3), dtype=np.uint8)  # moving scoreboard noise
    clip_gray = cv2.cvtColor(clip_bgr, cv2.COLOR_BGR2GRAY)
    res = register_to_ref(clip_gray, ref_data, sift, BOTTOM, P, use_ecc=True)
    assert res["ok"] is True, res
    est = to_field(np.array(res["H"]), [658.0, 450.0])
    assert np.linalg.norm(est - to_field(H_ref, [640.0, 460.0])) < 1.0

    class Spy:  # records the feature mask given to SIFT on the clip
        def detectAndCompute(self, img, mask):
            self.mask = mask
            return sift.detectAndCompute(img, mask)

    spy = Spy()
    register_to_ref(clip_gray, ref_data, spy, BOTTOM, P, use_ecc=False)
    assert spy.mask[550:].sum() == 0 and (spy.mask[:550] == 255).all()  # fails if the band is ignored


def test_field_mask_honours_the_band_top_and_bottom(P):
    H = sample_h()
    top = build_field_mask(H, (720, 1280), TOP, P)
    assert top[:170].sum() == 0 and top[170:].sum() > 0
    bot = build_field_mask(H, (720, 1280), BOTTOM, P)
    assert bot[550:].sum() == 0 and bot[:550].sum() > 0
    assert bot[600:620, 600:700].sum() == 0 and top[600:620, 600:700].sum() > 0  # field floor lives there: the band, not the field, decides


def line_test_plate(H, rows=TOP):
    """Bright floor, dark walls, two dark front HIVE feet with bright legs; band rows dark."""
    img = np.full((720, 1280), 30, dtype=np.uint8)
    corners = np.array([[-72, 72], [72, 72], [72, -72], [-72, -72]], dtype=np.float64)
    cv2.fillPoly(img, [np.round(to_image(H, corners)).astype(np.int32)], 150)
    for fx in (-24.73, 24.73):
        pt = np.round(to_image(H, [fx, -19.475])).astype(int)
        cv2.rectangle(img, (pt[0] - 4, pt[1] - 10), (pt[0] + 4, pt[1]), 40, -1)
        cv2.rectangle(img, (pt[0] - 3, pt[1] - 28), (pt[0] + 3, pt[1] - 11), 220, -1)
    return bar(img, rows)


def test_wall_edges_skip_start_points_in_a_bottom_band(P):
    H = sample_h()
    plate = line_test_plate(H, BOTTOM)
    blur = cv2.GaussianBlur(plate.astype(np.float32), (0, 0), 1.0)
    high = (0, 480)  # a taller bottom bar: the left wall starts at y=548 at its lowest sample, so cut higher
    free = find_wall_edges(blur, H, "left", (0, None), P, radius=10.0)
    banded = find_wall_edges(blur, H, "left", high, P, radius=10.0)
    assert free[:, 1].max() > 480 + 10  # control: edges exist inside the band rows
    assert 10 < len(banded) < len(free)
    assert banded[:, 1].max() < 480 + 10  # none starts inside the band (radius 10 px of slack)


def test_near_rail_ignores_a_rail_like_bar_inside_the_bottom_band(P):
    img = np.full((720, 1280), 150, dtype=np.uint8)
    img[600:612, :] = 25  # dark bar with floor above and below: what the rail detector wants
    blur = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.0)
    assert find_near_rail(blur, (0, None), P) is not None  # control: detectable when rows allow it
    assert find_near_rail(blur, BOTTOM, P) is None  # fails if the band is ignored


def test_refine_homography_lines_recovers_perturbed_and_fallbacks(P):
    H_true = sample_h()
    plate = line_test_plate(H_true)
    M_shift = np.array([[1.0, 0.0, 12.0], [0.0, 1.0, -8.0], [0.0, 0.0, 1.0]])
    H0 = H_true @ np.linalg.inv(M_shift)
    res = refine_homography_lines(plate, H0, TOP, P, camera=False)
    assert res["refine"] == "ok", res
    assert res["refine_reason"] is None and res["feet_count"] == 2
    assert all(res["line_inliers"][s] >= 12 for s in ("far", "left", "right"))
    assert max(res["line_rms_px"].values()) <= 1.5
    H_ref = np.asarray(res["H"], dtype=np.float64)
    pts = np.array([[640.0, 500.0], [500.0, 450.0], [780.0, 450.0]])
    err_before = np.max(np.linalg.norm(to_field(H0, pts) - to_field(H_true, pts), axis=1))
    err_after = np.max(np.linalg.norm(to_field(H_ref, pts) - to_field(H_true, pts), axis=1))
    assert err_after < err_before * 0.25 and err_after < 1.5

    blank = np.full((720, 1280), 120, dtype=np.uint8)
    fb = refine_homography_lines(blank, H0, TOP, P, camera=False)
    assert fb["refine"] == "fallback" and fb["refine_reason"] is not None
    assert np.allclose(fb["H"], H0 / H0[2, 2])

    H_bad_rail = cv2.findHomography(np.array([[448, 412], [960, 412], [1380, 712], [26, 712]], dtype=np.float64), DST_CORNERS, 0)[0]
    fb_rail = refine_homography_lines(line_test_plate(H_bad_rail), H_true, TOP, P, first_radius=140.0, camera=False)
    assert all(fb_rail["line_inliers"][s] >= 12 for s in ("far", "left", "right"))
    assert fb_rail["refine"] == "fallback" and "in-image points moved" in (fb_rail["refine_reason"] or "")
    assert np.allclose(fb_rail["H"], H_true / H_true[2, 2])

    H_steep = cv2.findHomography(np.array([[448, 412], [878, 412], [1480, 810], [-200, 810]], dtype=np.float64), DST_CORNERS, 0)[0]
    H0_steep = cv2.findHomography(np.array([[448, 412], [860, 412], [1360, 750], [-120, 750]], dtype=np.float64), DST_CORNERS, 0)[0]
    res_steep = refine_homography_lines(line_test_plate(H_steep), H0_steep, TOP, P, camera=False)
    assert res_steep["refine"] == "ok", res_steep
    assert res_steep["corner_shift_px"] > 60.0 and res_steep["in_image_shift_px"] < 120.0


def look_at_camera(pos, target, f=696.0):
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    z = target - pos
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    R = np.vstack([x, np.cross(z, x), z])
    return np.array([f, *cv2.Rodrigues(R)[0].ravel(), *(-R @ pos), 0.0, 0.0, 0.0])


def camera_plate(cam, rail_height=11.5):
    H = camera_to_h(cam, (720, 1280))
    img = line_test_plate(H)
    X = np.array([[-90.0, -72.0, rail_height, 1.0], [90.0, -72.0, rail_height, 1.0]])
    hom = (camera_matrix(cam, (720, 1280)) @ X.T).T
    a, b = (hom[:, :2] / hom[:, 2:3]).round().astype(int)
    cv2.line(img, tuple(a + [0, 4]), tuple(b + [0, 4]), 25, 9)
    return img, H


def test_camera_fit_with_rail_recovers_near_field(P):
    cam_true = look_at_camera([8.0, -137.0, 54.5], [0.0, 10.0, 0.0])
    cam_true[7:10] = (26.0, 0.0, 0.0)
    plate, H_true = camera_plate(cam_true)
    blur = cv2.GaussianBlur(plate.astype(np.float32), (0, 0), 1.0)
    assert find_near_rail(blur, TOP, P) is not None
    M_shift = np.array([[1.0, 0.0, 12.0], [0.0, 1.0, -8.0], [0.0, 0.0, 1.0]])
    H0 = H_true @ np.linalg.inv(M_shift)
    res = refine_homography_lines(plate, H0, TOP, P, rail_height=11.5, cam_prior_w=0.0)
    assert res["refine"] == "ok" and res["model"] == "hybrid", res
    assert abs(res["camera"]["f_px"] - 696.0) < 0.03 * 696.0
    H = np.asarray(res["H"])
    near = np.array([[-48.0, -60.0], [0.0, -60.0], [48.0, -60.0], [0.0, -48.0]])
    err = np.linalg.norm(to_field(H, to_image(H_true, near)) - near, axis=1)
    assert err.max() < 1.0, err
    res_nr = refine_homography_lines(plate, H0, TOP, P, use_rail=False, camera=False)
    assert res_nr["model"] == "homography"


def test_event_without_reference_is_manual_not_a_fit(P):
    refs = [{"name": "a", "events": ["CNSHQ1"], "day": "d1"}, {"name": "b", "events": ["CNSHQ2"], "day": "d2"}]
    assert [r["name"] for r in select_refs(refs, "CNSHQ2")] == ["b"]
    assert select_refs(refs, "CNHAQ1") == []
    plate = textured_plate(sample_h())
    res = register_clip_plate(plate, "CNHAQ1", (0, 170), P, refs=refs)
    assert res["status"] == "manual" and res["H"] is None and "CNHAQ1" in res["reason"]
