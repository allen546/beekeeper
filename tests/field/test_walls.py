"""Wall points: a click on a wall's foot whose place along the wall is free (2026-12-03)."""
import json
from pathlib import Path

import numpy as np
import pytest

from ftc_stats.field.fit_marks import errors_px, fit_h, fit_h_k, wall_errors_px
from ftc_stats.field.geometry import to_image
from ftc_stats.field.lens import Lens, lens_of, to_native
from ftc_stats.field.marked import MarkError, MIN_POINTS, Session, WALL_LABELS, fit_marked, make_entry, make_walls, split_clicks
from ftc_stats.field.camera import camera_to_h

from .test_lens import clicks
from .test_register import look_at_camera

H0 = camera_to_h(look_at_camera([8.0, -137.0, 54.5], [0.0, 10.0, 0.0]), (720, 1280))
REFS = json.loads(Path("data/field/refs.json").read_text())["refs"]


def wall_clicks(L, off=0.0):
    out = {}
    for side, x in (("left", -72.0 - off), ("right", 72.0 + off)):
        for n, y in enumerate((50.0, 5.0, -45.0)):
            out[f"wall_{side}_{n + 1}"] = tuple(to_native(to_image(H0, [x, y]), L))
    return out


@pytest.mark.parametrize("L", [Lens(), Lens(-0.2), Lens(-0.1, 550 / 720, 275.0)])
def test_error_is_the_distance_across_the_wall_and_free_along_it(L):
    assert np.abs(wall_errors_px(H0, make_walls(wall_clicks(L)), L)).max() < 0.1  # any place along the foot (clicks are rounded to 0.1 px)
    assert np.abs(wall_errors_px(H0, make_walls(wall_clicks(L, 6.0)), L)).min() > 5  # 6 in off the wall
    if L.k:
        assert np.abs(wall_errors_px(H0, make_walls(wall_clicks(L)), L._replace(k=0.0))).max() > 5  # fault case: the bend is needed


def test_error_matches_a_dense_search_of_the_curve():
    L = Lens(-0.2)
    curve = to_native(to_image(H0, np.c_[np.full(40001, -72.0), np.linspace(-110, 110, 40001)]), L)
    for p in ([20.0, 500.0], [250.0, 300.0], [140.0, 430.0]):
        e = wall_errors_px(H0, [{"img": p, "wall": "wall_left", "label": "w"}], L)[0]
        assert abs(e) == pytest.approx(np.linalg.norm(curve - p, axis=1).min(), abs=0.05)


def test_wall_points_fix_the_bend_where_floor_points_cannot():
    few = ["far_L", "far_R", "hive_fL", "hive_fR", "hive_nL", "hive_nR", "L_0", "R_0"]
    err = {"with": [], "without": []}
    rng = np.random.default_rng(3)
    for seed in range(8):
        pts = [p for p in clicks(-0.2, 2.0, seed)[0] if p["label"] in few]
        w = make_walls({l: np.add(v, rng.normal(0, 2, 2)) for l, v in wall_clicks(Lens(-0.2)).items()})
        near = [{"img": to_native(to_image(H0, f), Lens(-0.2)), "field": f} for f in ([-72.0, -60.0], [72.0, -60.0])]
        for name, walls in (("with", w), ("without", [])):
            r = fit_h_k(pts, walls=walls)
            err[name].append(errors_px(r["H"], near, lens_of(r)).max())
    assert np.median(err["with"]) < 0.6 * np.median(err["without"]), err


def test_a_wrong_wall_click_is_named_and_refused():
    pts, _ = clicks(0.0, 1.0, 1)
    w = wall_clicks(Lens())
    w["wall_left_2"] = (w["wall_left_2"][0] + 40.0, w["wall_left_2"][1])
    with pytest.raises(MarkError) as e:
        fit_marked(pts, walls=make_walls(w))
    assert e.value.labels == ["wall_left_2"]


def test_held_out_side_points_of_the_marked_views_get_closer_with_wall_points():
    """The side-wall points are used only as wall points. Their place along the wall is held out (across it is not)."""
    ratio = {}
    views = [r for r in REFS if not r["name"].startswith("USMOK")]  # 8+ clear points; USMOK has a guessed L_0
    for r in views:
        side = [p for p in r["points"] if p["label"][:2] in ("L_", "R_")]
        if not side:  # nothing to hold out (CNHAQ1 view2)
            continue
        rest = [p for p in r["points"] if p not in side]
        w = [{"img": p["img"], "label": p["label"], "wall": "wall_left" if p["label"][0] == "L" else "wall_right"} for p in side]
        base = lens_of(r)
        if base.k and len(rest) < 8:  # fit_marks.MIN_POINTS_K: too few for a bend (USWABON1 since its middle seams were removed: 7, where wall points gave 3.7 px against 3.0)
            continue
        fits = [fit_h_k(rest, base, x) if base.k else fit_h(rest, base, x) for x in ([], w)]
        med = [np.median(errors_px(f["H"], side, lens_of(f))) for f in fits]
        ratio[r["name"]] = med[1] / med[0]
    assert len(ratio) >= 7 and max(ratio.values()) < 1.03 and np.median(list(ratio.values())) < 0.9, ratio  # with the walls ignored all are 1


def test_wall_points_do_not_count_as_floor_points_and_reach_the_entry():
    s = Session(labels=WALL_LABELS)
    for _ in range(len(WALL_LABELS)):
        s.place((1.0, 2.0))
    assert len(s.clicks) < MIN_POINTS or not s.ready
    s.clicks.update({f"x{i}": (0.0, 0.0) for i in range(9)})
    assert not s.ready
    assert split_clicks({"wall_left_1": (1, 2), "pivot_mid": (3, 4), "far_L": (5, 6)}) == ({"far_L": (5, 6)}, {"pivot_mid": (3, 4)})
    e = make_entry(event="E", day="2026-01-01", view="v", plate_rel="p.png", points=clicks(-0.2)[0], band=(548, 720), marked_by="t",
                   plate_source="t", walls=make_walls(wall_clicks(Lens(-0.2))))
    assert len(e["walls"]) == 6 and max(map(abs, e["wall_errors_px"])) < 0.5 and e["total_points"] == 14


def test_far_wall_points_pull_a_far_wall_that_is_off():
    pts = [p for p in clicks(0.0, 1.0, 5, {"far_L": np.array([0.0, -4.0]), "far_R": np.array([0.0, -4.0])})[0]]
    w = make_walls({f"wall_far_{n}": tuple(to_image(H0, [x, 72.0])) for n, x in ((1, -30.0), (2, 30.0))})
    mid = [{"img": to_image(H0, [0.0, 72.0]), "wall": "wall_far", "label": "check"}]
    with_w, without = (abs(wall_errors_px(fit_h(pts, walls=x)["H"], mid)[0]) for x in (w, []))
    assert with_w < 0.7 * without and without > 1
    assert {"wall_far_1", "wall_far_2"} <= set(WALL_LABELS)
