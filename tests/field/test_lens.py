"""Lens bend: the model, its fit from clicks, and who gets blamed (CAONNYQ, 2026-12-03)."""
import json
from pathlib import Path

import numpy as np
import pytest

from ftc_stats.field.camera import camera_to_h
from ftc_stats.field.fit_marks import blame, errors_px, fit_auto, fit_h, fit_h_k
from ftc_stats.field.geometry import to_image
from ftc_stats.field.lens import Lens, to_native, to_straight
from ftc_stats.field.marked import SHORT_LABELS, FIELD_OF, MarkError, fit_marked, hive_check, make_points
from ftc_stats.field.project_game import project_points_3d

from .test_register import look_at_camera

REFS = json.loads(Path("data/field/refs.json").read_text())["refs"]
CAONNYQ = json.loads((Path(__file__).parent / "data/caonnyq_clicks_2026-12-03.json").read_text())


def clicks(k, noise=0.0, seed=0, dx=None, aspect=1.0):
    cam = look_at_camera([8.0, -137.0, 54.5], [0.0, 10.0, 0.0])
    H = camera_to_h(cam, (720, 1280))
    rng = np.random.default_rng(seed)
    out = {l: to_native(to_image(H, FIELD_OF[l]), Lens(k, aspect)) + rng.normal(0, noise, 2) for l in SHORT_LABELS}
    for l, d in (dx or {}).items():
        out[l] = out[l] + d
    return make_points(out), H


@pytest.mark.parametrize("k", [-0.4, -0.25, -0.05, 0.0, 0.1])
@pytest.mark.parametrize("a", [1.0, 0.75, (550 / 720, 275.0)])
def test_straight_and_native_are_inverse_over_the_whole_picture(k, a):
    g = np.stack(np.meshgrid(np.linspace(0, 1279, 30), np.linspace(0, 719, 20)), -1).reshape(-1, 2)
    assert np.abs(to_native(to_straight(g, Lens(k, *np.atleast_1d(a))), Lens(k, *np.atleast_1d(a))) - g).max() < 1e-6
    if k or a != 1.0:
        assert np.abs(to_straight(g, Lens(k, *np.atleast_1d(a))) - g).max() > 10  # and it does something


@pytest.mark.parametrize("k", [-0.35, -0.2, -0.1, 0.08])
def test_fit_recovers_k_and_floor(k):
    for seed in range(3):
        pts, H = clicks(k, 1.5, seed)
        r = fit_auto(pts)
        assert r["lens_k"] == pytest.approx(k, abs=max(0.04, 4 * (r["lens_k_sd"] or 0))) and r["lens_k"] != 0
    r = fit_h_k(clicks(k)[0])
    assert r["lens_k"] == pytest.approx(k, abs=1e-3) and r["max_error_px"] < 0.2


def test_straight_lens_keeps_k_zero():
    assert all(fit_auto(clicks(0.0, 2.5, s)[0])["lens_k"] == 0 for s in range(8))
    assert all(fit_auto(r["points"])["lens_k"] == 0 for r in REFS if not r.get("lens_k"))


def test_caonnyq_blames_the_wrong_click_not_the_lens():
    """The plain homography blamed L_m48; the wrong click is p48_m48 (about 21 px)."""
    pts = make_points(CAONNYQ)
    with pytest.raises(MarkError) as e:
        fit_marked(pts)
    assert e.value.labels == ["p48_m48"] and e.value.lens.k == pytest.approx(-0.248, abs=0.02)
    assert blame_plain(pts) != ["p48_m48"]  # fault case: without the bend the blame is wrong
    r = fit_marked([p for p in pts if p["label"] != "p48_m48"])
    assert r["max_error_px"] < 3.5 and fit_h([p for p in pts if p["label"] != "p48_m48"])["max_error_px"] > 8


def blame_plain(pts):
    from ftc_stats.field.fit_marks import _drop
    keep, r = _drop(pts, 10.0, lambda q, w: fit_h(q), 6)
    e = errors_px(r["H"], pts)
    return [p["label"] for p, x in zip(pts, e) if x > 10]


def test_bent_lens_with_one_wrong_click_blames_it():
    for lab in ("far_R", "L_0", "m48_m48", "hive_fL"):
        pts, _ = clicks(-0.2, 1.0, 1, {lab: np.array([25.0, 10.0])})
        assert blame(pts, 10.0)[0] == [lab]


def test_hive_check_compares_in_native_px():
    cam = look_at_camera([8.0, -137.0, 54.5], [0.0, 10.0, 0.0])
    at = project_points_3d(cam, [[0.0, 0.0, 43.95]])[0]
    assert hive_check(cam, {"pivot_mid": to_native(at, Lens(-0.2))}, lens=Lens(-0.2))["max_err_px"] < 0.11
    assert hive_check(cam, {"pivot_mid": to_native(at, Lens(-0.2))}, lens=Lens())["max_err_px"] > 1


def test_moved_camera_is_registered_through_the_lens():
    """CAONNYQ's plate re-imaged as if the camera turned a little (a homography in straight px): the known turn must come back."""
    import cv2
    from ftc_stats.field.lens import PLAIN, lens_of, straight_rows
    from ftc_stats.field.params import load_params, load_refs
    from ftc_stats.field.register import prepare_ref, register_plate
    P = load_params()
    ref = next(r for r in load_refs() if r["name"].startswith("CAONNYQ"))
    L = lens_of(ref)
    assert L.k < -0.1 and L.aspect == 0.75
    plate = cv2.imread(ref["plate"])
    turn = np.array([[1.01, 0.008, -14.0], [-0.006, 1.008, 7.0], [4e-6, -3e-6, 1.0]])  # straight ref -> straight clip
    g = np.stack(np.meshgrid(np.arange(1280), np.arange(720)), -1).astype(float)
    src = to_native(to_image(turn, to_straight(g.reshape(-1, 2), L)), L).reshape(720, 1280, 2).astype(np.float32)  # to_image applies inv(turn)
    clip = cv2.remap(plate, src[..., 0], src[..., 1], cv2.INTER_LINEAR)
    H_true = np.array(ref["H"]) @ np.linalg.inv(turn)
    F = np.array([[x, y] for x in (-60.0, 0.0, 60.0) for y in (-48.0, 0.0, 60.0)])
    pts = to_native(to_image(H_true, F), L)
    errs = {}
    for name, r in (("lens", ref), ("plain", {**ref, "lens_k": 0.0, "aspect": 1.0,
                                             "H": fit_h(ref["points"])["H"]})):
        res = register_plate(clip, [prepare_ref(r, P)], (548, 720), P)
        assert res["status"] == "ok", res["reason"]
        from ftc_stats.field.geometry import to_field
        errs[name] = np.linalg.norm(to_field(np.array(res["H"]), to_straight(pts, lens_of(res))) - F, axis=1).max()
    assert errs["lens"] < 0.7, errs
    assert errs["plain"] > 2 * errs["lens"], errs  # fault case: ignoring the lens is worse
    rows = straight_rows((0, 548), L)
    assert 548 < rows[1] < 720 and straight_rows((0, 548), PLAIN) == (0, 548)


def test_robot_box_maps_through_the_lens():
    from ftc_stats.field.camera import camera_matrix, camera_to_h
    from ftc_stats.track.detect import classify_box, proj_cube_wh
    L = Lens(-0.2, 0.75)
    cam = look_at_camera([8.0, -137.0, 54.5], [0.0, 10.0, 0.0])
    H, P = camera_to_h(cam, (720, 1280)), camera_matrix(cam, (720, 1280))
    for xy in ((-60.0, -30.0), (60.0, 60.0)):
        edge = to_native(to_image(H, [xy[0], xy[1] - 9.0]), L)
        w, h = proj_cube_wh(P, *xy, lens=L)
        box = [edge[0] - w / 2, edge[1] - h, edge[0] + w / 2, edge[1]]
        got = classify_box(box, H, P, L)
        assert abs(got["fx"] - xy[0]) < 0.2 and abs(got["fy"] - xy[1]) < 0.2 and got["tag"] == "ok"
        bad = classify_box(box, H, P)
        assert np.hypot(bad["fx"] - xy[0], bad["fy"] - xy[1]) > 2


def test_field_mask_comes_back_to_the_native_picture():
    from ftc_stats.field.lens import mask_to_native, straighten_image
    L = Lens(-0.2, 0.75)
    m = np.zeros((720, 1280), np.uint8)
    m[300:500, 400:900] = 255
    n = mask_to_native(m, L)
    back = straighten_image(n, L)
    assert (np.abs(back.astype(int) - m) > 128).mean() < 0.004 and (n != m).mean() > 0.02


def test_squeeze_moves_heights_not_the_floor():
    """CAONNYQ (4:3 stretched to 16:9): the floor fits with either aspect, the axle brackets only with 0.75.
    Brackets read by eye from the plate, about +-4 px."""
    from ftc_stats.field.fit_marks import lens_of
    from ftc_stats.field.marked import camera_for_floor_h
    pts = make_points({**CAONNYQ, "p48_m48": [932.5, 477.4]})
    err = {}
    for s in (1.0, 0.75):
        r = fit_marked(pts, Lens(0.0, s))
        assert r["max_error_px"] < 5
        cam = camera_for_floor_h(np.array(r["H"]), (720, 1280))
        err[s] = hive_check(cam["params"], {"pivot_left": (590, 235), "pivot_right": (716, 235)}, lens=lens_of(r))["max_err_px"]
    assert err[0.75] < 8 and err[1.0] > 40


def test_layout_fit550_explains_the_pivots_of_usmoksswm2():
    """Allen's clicks: the pivots are 75 px off with the full canvas, 50 with 4:3; a 16:9 feed in 550 rows explains them."""
    from ftc_stats.field.lens import LAYOUTS, lens_of
    from ftc_stats.field.marked import camera_for_floor_h
    ref = next(r for r in REFS if r["name"].startswith("USMOKSSWM2"))
    clicks = {p["label"]: tuple(p["img"]) for p in ref["hive_check"]["points"]}
    err = {}
    for name, v in LAYOUTS.items():
        r = fit_marked(ref["points"], Lens(0.0, *v))
        cam = camera_for_floor_h(np.array(r["H"]), (720, 1280))
        err[name] = hive_check(cam["params"], clicks, lens=lens_of(r))["max_err_px"]
    assert err["fit550"] < 25 and err["full"] > 60 and err["stretch43"] > 35, err
