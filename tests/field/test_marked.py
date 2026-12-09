"""Marking helpers (pure functions): label catalogue, points -> H, H -> camera, refs.json entry, check render."""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from ftc_stats.field.camera import camera_matrix, camera_to_h
from ftc_stats.field.geometry import HIVE_HALF_X, HIVE_HALF_Y, to_image
from ftc_stats.field.marked import (CATALOGUE, FIELD_OF, MIN_POINTS, append_ref, camera_for_floor_h, fit_marked,
                                    make_entry, make_points, reprojection_px)
from ftc_stats.field.params import FIELD_DATA, load_refs
from ftc_stats.field.project_game import project_points_3d
from ftc_stats.field.register import prepare_ref, register_plate
from ftc_stats.field.render import hive_boxes_3d, render_check, render_result

from .test_register import look_at_camera

REFS = json.loads((FIELD_DATA / "refs.json").read_text())["refs"]


def synthetic_clicks(cam, labels=None):
    """What a perfect person would click: the catalogue points projected by a known camera (with a 3D HIVE foot offset ignored: all z=0)."""
    P = camera_matrix(cam, (720, 1280))
    out = {}
    for label, (x, y) in CATALOGUE:
        if labels is not None and label not in labels:
            continue
        px = project_points_3d(cam, [[x, y, 0.0]])[0]
        if 0 <= px[0] < 1280 and 180 <= px[1] < 720:
            out[label] = tuple(px)
    return out


@pytest.fixture(scope="module")
def cam_true():
    cam = look_at_camera([8.0, -137.0, 54.5], [0.0, 10.0, 0.0])
    cam[7:10] = (26.0, 0.0, 0.0)  # principal point 26 px right of centre, as the Shanghai fits
    return cam


def test_catalogue_matches_every_label_already_in_refs_json():
    """The label set is the one refs.json uses: same name -> same field coordinates (fails if the naming or a sign is off)."""
    seen = 0
    for r in REFS:
        for p in r["points"]:
            assert p["label"] in FIELD_OF, p["label"]
            assert FIELD_OF[p["label"]] == tuple(p["field"]), p["label"]
            seen += 1
    assert seen > 90
    assert len({l for l, _ in CATALOGUE}) == len(CATALOGUE)  # labels are unique
    assert FIELD_OF["hive_nL"] == (-HIVE_HALF_X, -HIVE_HALF_Y) and FIELD_OF["m24_p48"] == (-24.0, 48.0)


def test_points_to_h_recovers_the_true_floor_homography(cam_true):
    pts = make_points(synthetic_clicks(cam_true))
    assert len(pts) >= 30
    r = fit_marked(pts)
    H_true = camera_to_h(cam_true, (720, 1280))
    grid = np.array([[x, y] for x in (-48.0, 0.0, 48.0) for y in (-48.0, 0.0, 48.0)])
    assert np.abs(to_image(np.array(r["H"]), grid) - to_image(H_true, grid)).max() < 0.05  # px
    assert r["inliers"] == r["total_points"] and reprojection_px(np.array(r["H"]), pts).max() < 0.15  # clicks are rounded to 0.1 px


def test_fit_refuses_too_few_collinear_and_inconsistent_points(cam_true):
    pts = make_points(synthetic_clicks(cam_true))
    with pytest.raises(ValueError, match="at least"):
        fit_marked(pts[: MIN_POINTS - 1])
    row = [p for p in pts if p["field"][1] == 72.0]
    assert len(row) >= MIN_POINTS - 1
    with pytest.raises(ValueError, match="collinear"):
        fit_marked((row * 2)[:MIN_POINTS + 2] if len(row) < MIN_POINTS else row)
    bad = json.loads(json.dumps(pts))
    bad[5]["img"] = [bad[5]["img"][0] + 150.0, bad[5]["img"][1] - 90.0]  # one click on the wrong seam
    with pytest.raises(ValueError, match="disagree"):
        fit_marked(bad)


def test_make_points_refuses_unknown_labels_and_keeps_catalogue_order():
    with pytest.raises(ValueError, match="unknown"):
        make_points({"far_L": (1, 2), "nope": (3, 4)})
    pts = make_points({"near_R": (5, 6), "far_L": (1, 2)})
    assert [p["label"] for p in pts] == ["far_L", "near_R"] and pts[0]["field"] == [-72.0, 72.0]


def test_camera_from_floor_h_reproduces_h_and_the_hive_height(cam_true):
    """ppx has as many unknowns as a homography has, so a camera that makes the same floor reproduces heights too."""
    H = camera_to_h(cam_true, (720, 1280))
    cam = camera_for_floor_h(H, (720, 1280))
    assert cam is not None and cam["grid_rms_px"] < 0.05
    top = np.array([[HIVE_HALF_X, HIVE_HALF_Y, 43.95], [-HIVE_HALF_X, -HIVE_HALF_Y, 43.95], [12.75, 0.0, 65.6]])
    err = np.linalg.norm(project_points_3d(cam["params"], top) - project_points_3d(cam_true, top), axis=1)
    assert err.max() < 2.0, err
    # a floor-only camera that ignores the principal point (variant pinhole) puts the HIVE tops somewhere else: the check can fail
    assert camera_for_floor_h(H, (720, 1280), variant="pinhole") is None  # its floor fit leaves > 0.5 px


def test_render_draws_floor_grid_and_hive_where_the_camera_says(cam_true):
    H = camera_to_h(cam_true, (720, 1280))
    cam = camera_for_floor_h(H, (720, 1280))["params"]
    plate = np.zeros((720, 1280, 3), np.uint8)
    img = render_check(plate, H, cam)
    boxes = hive_boxes_3d()
    px = np.round(project_points_3d(cam, boxes["frame"])).astype(int)
    for x, y in px:  # the 8 frame corners are drawn (green, anti-aliased: look in a 3x3 window)
        win = img[y - 1:y + 2, x - 1:x + 2].astype(int)
        assert (win[..., 1] - win[..., 0] > 100).any()
    feet = np.round(to_image(H, [[-HIVE_HALF_X, -HIVE_HALF_Y], [HIVE_HALF_X, HIVE_HALF_Y]])).astype(int)
    assert np.abs(px[[0, 3]] - feet).max() <= 1  # frame bottom corners = H of the HIVE feet (near-left, far-right)
    assert (img != 0).any(axis=2).sum() > 3000
    no_cam = render_check(plate, H, None)
    assert not (no_cam == (0, 255, 0)).all(axis=2).any()  # without a camera no HIVE is drawn (control)
    assert render_check(plate, H, cam, alliance_left="blue")[..., 2].sum() != img[..., 2].sum()  # cell colours swap sides
    man = render_result(plate, {"H": None, "reason": "camera moved"})
    assert man.any() and not (man == (255, 220, 0)).all(axis=2).any()


def test_entry_roundtrip_registers_its_own_plate_and_refuses_duplicates(tmp_path, P):
    """Points of an existing reference, re-entered through the helpers into a copy of refs.json, then registered against."""
    src = REFS[0]
    (tmp_path / "ref_plates").mkdir()
    shutil.copy(FIELD_DATA / src["plate"], tmp_path / "ref_plates" / "X.png")
    refs_path = tmp_path / "refs.json"
    refs_path.write_text(json.dumps({"refs": []}))
    clicks = {p["label"]: tuple(p["img"]) for p in src["points"]}
    entry = make_entry(event="USTEST1", day="2026-12-01", view="main", plate_rel="ref_plates/X.png", points=make_points(clicks),
                       band=(0, 170), marked_by="unit-test", plate_source="copy of CNSHQ1_Q007 for the test", date="2026-12-01")
    assert entry["name"] == "USTEST1_2026-12-01_main" and entry["source"] == "marked" and entry["events"] == ["USTEST1"]
    assert entry["marked_by"] == "unit-test" and entry["plate_source"] and entry["median_error_px"] < 5
    append_ref(refs_path, entry)
    with pytest.raises(ValueError, match="already exists"):
        append_ref(refs_path, entry)
    append_ref(refs_path, {**entry, "marked_by": "second"}, replace=True)
    refs = load_refs(refs_path)
    assert len(refs) == 1 and refs[0]["marked_by"] == "second" and Path(refs[0]["plate"]).exists()
    res = register_plate(cv2.imread(refs[0]["plate"]), [prepare_ref(refs[0], P)], (0, 170), P)
    assert res["status"] == "ok" and res["marked_by"] == "second"


def test_session_flow_place_skip_back_accept_and_prefill():
    from ftc_stats.field.marked import MarkError, Session

    s = Session(prefill={"far_m48": (520.0, 415.0)}, labels=["far_L", "far_m48", "far_p48"])
    assert s.label == "far_L" and not s.accept()  # no guess for far_L
    s.skip()
    assert s.label == "far_m48" and "far_L" in s.skipped and "far_L" not in s.clicks
    assert s.accept() and s.clicks["far_m48"] == (520.0, 415.0) and s.label == "far_p48"
    s.back()
    s.place((530.5, 416.0))  # replaces the accepted guess
    assert s.clicks["far_m48"] == (530.5, 416.0)
    s.place((800, 415))
    assert s.finished and s.label is None and not s.ready
    with pytest.raises(ValueError):
        s.place((1, 1))
    s.back()
    assert s.label == "far_p48"


def test_prefill_clicks_projects_catalogue_points_inside_the_image(cam_true):
    from ftc_stats.field.marked import prefill_clicks

    H = camera_to_h(cam_true, (720, 1280))
    pre = prefill_clicks(H, rows=(170, None))
    assert "m48_0" in pre and np.allclose(pre["m48_0"], to_image(H, [-48.0, 0.0]), atol=1e-6)
    assert all(0 <= x < 1280 and 170 <= y < 720 for x, y in pre.values())
    low = prefill_clicks(H, rows=(0, 500))  # bar at the bottom (CAONNYQ 2026-12-02: near_0 was offered under it)
    assert 0 < len(low) < len(prefill_clicks(H)) and all(y < 500 for _, y in low.values())


def test_mark_ref_script_headless_writes_plate_check_and_entry(tmp_path, capsys):
    """scripts/field/mark_ref.py --points-json --accept on a CNSHQ1 reference plate and its own points, into a temp copy of refs.json."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("mark_ref", Path(__file__).resolve().parents[2] / "scripts" / "field" / "mark_ref.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = REFS[1]
    refs_path = tmp_path / "refs.json"
    refs_path.write_text(json.dumps({"refs": []}))
    pj = tmp_path / "clicks.json"
    pj.write_text(json.dumps({p["label"]: p["img"] for p in src["points"]}))
    args = ["--event", "USTEST1", "--day", "2026-12-01", "--view", "main", "--plate", str(FIELD_DATA / src["plate"]), "--by", "unit-test",
            "--plate-source", "test copy", "--refs", str(refs_path), "--points-json", str(pj), "--accept", "--preview-out", str(tmp_path / "p.jpg")]
    assert mod.main(args) == 0
    ent = json.loads(refs_path.read_text())["refs"][0]
    assert ent["name"] == "USTEST1_2026-12-01_main" and ent["marked_by"] == "unit-test" and ent["plate_source"] == "test copy"
    assert (tmp_path / "ref_plates" / "USTEST1_2026-12-01_main.png").exists() and (tmp_path / "ref_plates" / "USTEST1_2026-12-01_main_check.jpg").exists()
    assert mod.main(args) == 2  # the same reference again is refused without --replace
    assert mod.main(args + ["--replace"]) == 0
    bad = json.loads(pj.read_text())
    label = "hive_nL" if "hive_nL" in bad else next(iter(bad))
    bad[label] = [bad[label][0] + 200, bad[label][1] - 120]
    pj.write_text(json.dumps(bad))
    assert mod.main(args[:-5] + ["--points-json", str(pj), "--replace"]) == 1  # a wrong click is not written


def test_mark_ref_window_loop_with_scripted_clicks_and_keys(monkeypatch):
    """The window loop with HighGUI replaced by a script: clicks place, s skips, b goes back, d needs 8 points, q quits."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("mark_ref2", Path(__file__).resolve().parents[2] / "scripts" / "field" / "mark_ref.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from ftc_stats.field.marked import Session

    def run(script):
        cb = {}
        it = iter(script)
        monkeypatch.setattr(mod.cv2, "namedWindow", lambda *a, **k: None)
        monkeypatch.setattr(mod.cv2, "setMouseCallback", lambda w, f: cb.update(f=f))
        monkeypatch.setattr(mod.cv2, "imshow", lambda *a: None)

        def wait(_):
            kind, v = next(it)
            if kind == "click":
                cb["f"](mod.cv2.EVENT_LBUTTONDOWN, v[0] + mod.PAD[0], v[1] + mod.PAD[1], 0, None)
                return 255
            return ord(v) if isinstance(v, str) else v
        monkeypatch.setattr(mod.cv2, "waitKey", wait)
        sess = Session()
        return mod.mark_in_window(np.zeros((720, 1280, 3), np.uint8), sess, (0, 170)), sess

    out, s = run([("click", (10, 300)), ("key", "s"), ("click", (40, 300)), ("key", "b"), ("click", (41, 301)), ("key", "d"), ("key", "q")])
    assert out == "quit"  # d with 2 points is refused, q ends
    assert s.clicks == {"far_L": (10.0, 300.0), "far_m24": (41.0, 301.0)} and s.skipped == {"far_m48"} and s.label == "far_0"
    # 30 px apart: a press within DRAG_RADIUS_PX of a placed point drags it instead of placing the next one
    out, s = run([("click", (10 + 30 * i, 300)) for i in range(8)] + [("key", "d")])
    assert out == "done" and len(s.clicks) == 8


def test_mark_ref_window_drag_moves_a_placed_point(monkeypatch):
    """Press on a placed point, move, release: the point moves and no new point is placed."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("mark_ref3", Path(__file__).resolve().parents[2] / "scripts" / "field" / "mark_ref.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from ftc_stats.field.marked import Session
    cb = {}
    events = iter([(mod.cv2.EVENT_LBUTTONDOWN, (10, 300), 0), (mod.cv2.EVENT_LBUTTONUP, (10, 300), 0),
                   (mod.cv2.EVENT_LBUTTONDOWN, (12, 302), 0), (mod.cv2.EVENT_MOUSEMOVE, (40, 320), mod.cv2.EVENT_FLAG_LBUTTON),
                   (mod.cv2.EVENT_LBUTTONUP, (40, 320), 0), None])
    monkeypatch.setattr(mod.cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(mod.cv2, "setMouseCallback", lambda w, f: cb.update(f=f))
    monkeypatch.setattr(mod.cv2, "imshow", lambda *a: None)

    def wait(_):
        e = next(events)
        if e is None:
            return ord("q")
        cb["f"](e[0], e[1][0] + mod.PAD[0], e[1][1] + mod.PAD[1], e[2], None)
        return 255
    monkeypatch.setattr(mod.cv2, "waitKey", wait)
    s = Session(labels=["far_L", "far_R", "L_0"])
    mod.mark_in_window(np.zeros((720, 1280, 3), np.uint8), s, (0, 170))
    assert s.clicks == {"far_L": (40.0, 320.0)} and s.label == "far_R"


def test_draw_marking_fits_insets_with_bottom_overlay_band():
    """Bottom overlay bar (600,720): the loupe must fit in the image (it crashed at y0 = 560 on CAONNYQ, 2026-12-02)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("mark_ref4", Path(__file__).resolve().parents[2] / "scripts" / "field" / "mark_ref.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from ftc_stats.field.marked import Session
    for band in [(600, 720), (0, 170)]:
        vis = mod.draw_marking(np.zeros((720, 1280, 3), np.uint8), Session(), (640, 360), band)
        assert vis.shape == (720 + mod.PAD[1] + mod.PAD[3], 1280 + mod.PAD[0] + mod.PAD[2], 3)


def _script(name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[2] / "scripts" / "field" / "mark_ref.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _short_points(cam):
    from ftc_stats.field.marked import SHORT_LABELS
    return make_points(synthetic_clicks(cam, SHORT_LABELS))


@pytest.mark.parametrize("label", ["far_R", "far_L", "L_0", "hive_nR", "m48_m48", "p48_m48"])
def test_refused_fit_blames_the_moved_point_near_or_far(cam_true, label):
    """The limit is in px, so a 25 px error is refused and blamed on the moved point at any depth."""
    pts = json.loads(json.dumps(_short_points(cam_true)))
    p = next(p for p in pts if p["label"] == label)
    p["img"] = [p["img"][0] + 20.0, p["img"][1] + 15.0]
    with pytest.raises(ValueError, match="disagree") as e:
        fit_marked(pts)
    assert e.value.labels == [label]
    err = reprojection_px(np.array(e.value.H), pts)
    assert abs(err[pts.index(p)] - 25.0) < 1.0 and np.median(err) < 1.0  # the error shown is the real one


def test_far_corner_4px_off_is_accepted(cam_true):
    """CAONNYQ 2026-12-02: the 3 in rule refused far corners 3-4 px off; click noise must pass."""
    pts = json.loads(json.dumps(_short_points(cam_true)))
    p = next(p for p in pts if p["label"] == "far_R")
    p["img"] = [p["img"][0], p["img"][1] - 4.0]
    assert fit_marked(pts)["max_error_px"] < 4.5


def test_every_accepted_reference_passes_the_px_rule():
    for r in REFS:
        assert fit_marked(r["points"])["max_error_px"] <= 10.0, r["name"]


def test_refused_preview_cannot_be_accepted_until_the_point_is_dragged_back(cam_true, monkeypatch):
    from ftc_stats.field.marked import SHORT_LABELS, Session
    mod = _script("mark_ref5")
    sess = Session(labels=SHORT_LABELS)
    sess.clicks = {p["label"]: tuple(p["img"]) for p in _short_points(cam_true)}
    good = sess.clicks["far_R"]
    bad = (good[0] + 40.0, good[1] + 30.0)
    sess.clicks["far_R"] = bad
    sess.goto("far_R")  # the asked label must be draggable in the preview
    E, i = mod.cv2, lambda p: (int(round(p[0])), int(round(p[1])))
    script = iter(["a", "a", (E.EVENT_LBUTTONDOWN, i(bad), 0), (E.EVENT_MOUSEMOVE, i(good), E.EVENT_FLAG_LBUTTON),
                   (E.EVENT_LBUTTONUP, i(good), 0), "a"])
    cb, seen = {}, []
    monkeypatch.setattr(mod.cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(mod.cv2, "setMouseCallback", lambda w, f: cb.update(f=f))
    monkeypatch.setattr(mod.cv2, "imshow", lambda w, v: seen.append(v))

    def wait(_):
        s = next(script)
        if isinstance(s, str):
            return ord(s)
        cb["f"](s[0], s[1][0] + mod.PAD[0], s[1][1] + mod.PAD[1], s[2], None)
        return 255
    monkeypatch.setattr(mod.cv2, "waitKey", wait)
    ans, points, built = mod.preview_in_window(np.zeros((720, 1280, 3), np.uint8), sess, (548, 720))
    assert ans == "accept" and next(script, "end") == "end"  # the two early a were ignored
    assert built[0]["max_error_px"] < 1.5 and sess.clicks["far_R"] == tuple(map(float, i(good)))
    assert len(seen) == 6 and (seen[0] != seen[-1]).any()


def test_refused_errors_are_drawn_red(cam_true):
    mod = _script("mark_ref6")
    pts = json.loads(json.dumps(_short_points(cam_true)))
    ok = mod.build_preview(np.zeros((720, 1280, 3), np.uint8), pts, (548, 720))
    pts[1]["img"][0] += 40.0
    ref = mod.build_preview(np.zeros((720, 1280, 3), np.uint8), pts, (548, 720))
    x, y = (int(round(v)) + o for v, o in zip(pts[1]["img"], mod.PAD))
    assert ok[0] is not None and ref[0] is None and ref[4] == ["far_R"]
    assert tuple(ref[2][y - 5, x]) == (0, 0, 255) and tuple(ok[2][y - 5, x]) != (0, 0, 255)


def test_panels_never_cover_the_picture():
    """Allen, 2026-12-03: the status strip must not cover the field; black margins around the picture."""
    from ftc_stats.field.marked import Session
    mod = _script("mark_ref7")
    vis = mod.draw_marking(np.full((720, 1280, 3), 90, np.uint8), Session(), (640, 360), (548, 720))
    l, t, r, b = mod.PAD
    assert vis.shape == (720 + t + b, 1280 + l + r, 3)
    assert (vis[t:t + 720, l:l + 1280] == 90).all() and (vis[t + 720:] > 0).any()


def test_click_in_the_margin_places_nothing_and_offsets_are_removed(monkeypatch):
    from ftc_stats.field.marked import Session
    mod = _script("mark_ref8")
    cb, ev = {}, iter([(5, 5), (mod.PAD[0] + 300, mod.PAD[1] + 200), None])
    monkeypatch.setattr(mod.cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(mod.cv2, "setMouseCallback", lambda w, f: cb.update(f=f))
    monkeypatch.setattr(mod.cv2, "imshow", lambda *a: None)

    def wait(_):
        p = next(ev)
        if p is None:
            return ord("q")
        cb["f"](mod.cv2.EVENT_LBUTTONDOWN, *p, 0, None)
        cb["f"](mod.cv2.EVENT_LBUTTONUP, *p, 0, None)
        return 255
    monkeypatch.setattr(mod.cv2, "waitKey", wait)
    s = Session(labels=["far_L", "far_R"])
    mod.mark_in_window(np.zeros((720, 1280, 3), np.uint8), s, (0, 170))
    assert s.clicks == {"far_L": (300.0, 200.0)}


def test_labels_option_refuses_unknown_and_repeated(tmp_path):
    mod = _script("mark_ref9")
    refs = tmp_path / "refs.json"
    refs.write_text(json.dumps({"refs": []}))
    args = ["--event", "T", "--day", "2026-12-03", "--view", "main", "--plate", str(FIELD_DATA / REFS[0]["plate"]), "--by", "t", "--plate-source", "t", "--refs", str(refs)]
    for bad in ("far_L,nope", "far_L,far_L"):
        assert mod.main(args + ["--labels", bad]) == 2


def test_mirrored_reference_sends_the_clip_to_manual(P):
    from ftc_stats.field.register import register_clip_plate
    ref = load_refs()[0]
    plate, band, ev = cv2.imread(ref["plate"]), tuple(ref["overlay_band"]), ref["events"][0]
    assert register_clip_plate(plate, ev, band, P, refs=[ref])["status"] == "ok"
    res = register_clip_plate(plate, ev, band, P, refs=[{**ref, "mirrored": True}])
    assert res["status"] == "manual" and res["H"] is None and "mirrored" in res["reason"]
    assert make_entry(event="T", day="d", view="v", plate_rel="p", points=ref["points"], band=band, marked_by="t", plate_source="t", mirrored=True)["mirrored"] is True
