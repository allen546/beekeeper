"""Hand-marked field references: the points a person marks, the fit to H and a camera, the refs.json entry.

New module (2026-12-01, semi-automatic Stage 2). Pure functions on data; the window is scripts/field/mark_ref.py.
Point labels and field coordinates follow data/field/refs.json (archive marking tool scratch/external/refmark.py,
ftcscout-archive-2026-11-28): wall points "far_L", "far_m48", "L_p48", "R_0"; floor tile seams "m48_p24" = (x -48, y +24)
(m = minus, p = plus, 0 = zero; x first, then y). Field inches, origin at the centre, +X right, +Y away from the audience.
"""
from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

import cv2
import numpy as np

from .camera import camera_from_h, camera_matrix, fit_camera
from .fit_marks import WALLS, blame, worst_px, wall_errors_px, errors_px as reprojection_px, fit_auto  # noqa: F401 (reprojection_px re-exported)
from .geometry import FIELD_HALF, HIVE_HALF_X, HIVE_HALF_Y, to_image
from .lens import PLAIN, Lens, lens_of, to_native

MIN_POINTS = 8  # a hand-marked reference needs at least this many points (4 define H; the rest check it)
# Click error limits in image px (measured 2026-12-03 on the 5 accepted references, image least squares: max 5.0-8.5 px,
# 3 of 5 have points over 6 px; docs/measurements/2026-12-02-s0b-refs.md).
WARN_PX = 6.0  # shown in orange: look at it again
LIMIT_PX = 10.0  # the fit is refused
GRID_IN = (-48.0, -24.0, 0.0, 24.0, 48.0)


def _v(x: float) -> str:
    return "0" if x == 0 else ("p" if x > 0 else "m") + f"{abs(x):g}"


# Outer tape corners of the LOADING ZONES and the GARDEN ends (manual p. 65-66: 23 x 11 in and 23 x 2 in, "approximately").
# Positions, not colours: the field is the same after a half turn, so they hold with blue on the left too (not when mirrored).
# The tape is laid by hand: at CNSHQ it is far off, at 6 other venues within a few px by eye (2026-12-02-s0b-refs.md).
TAPE = {"lz_R_far": (61.0, -24.5), "lz_R_near": (61.0, -47.5), "lz_L_far": (-61.0, 47.5), "lz_L_near": (-61.0, 24.5),
        "garden_far": (49.0, 70.0), "garden_near": (-49.0, -70.0)}
TAPE_LABELS = list(TAPE)


def _catalogue() -> list[tuple[str, tuple[float, float]]]:
    """Ordered (label, field xy), the order a person is asked: far wall, side walls, HIVE feet, floor seams (far to near), near wall."""
    out = [("far_L", (-72.0, 72.0))]
    out += [(f"far_{_v(x)}", (x, 72.0)) for x in GRID_IN]
    out.append(("far_R", (72.0, 72.0)))
    for y in reversed(GRID_IN):
        out += [(f"L_{_v(y)}", (-72.0, y)), (f"R_{_v(y)}", (72.0, y))]
    out += [("hive_fL", (-HIVE_HALF_X, HIVE_HALF_Y)), ("hive_fR", (HIVE_HALF_X, HIVE_HALF_Y)),
            ("hive_nL", (-HIVE_HALF_X, -HIVE_HALF_Y)), ("hive_nR", (HIVE_HALF_X, -HIVE_HALF_Y))]
    for y in reversed(GRID_IN):
        out += [(f"{_v(x)}_{_v(y)}", (x, y)) for x in GRID_IN]
    tape = list(TAPE.items())
    out += [("near_L", (-72.0, -72.0))] + [(f"near_{_v(x)}", (x, -72.0)) for x in GRID_IN] + [("near_R", (72.0, -72.0))]
    return out + tape


CATALOGUE = _catalogue()
FIELD_OF = dict(CATALOGUE)

# HIVE height check (Allen, 2026-12-02: "its feet at 0, and the central axis"). The feet are floor points above
# (hive_fL..hive_nR). The axle is the HIVE's pivot: it does not move when the HIVE tips, so it is sharp even in a
# match-median plate. It runs along x at y = 0, z = pivot_z_in (data/field/game_3d.json). The frame legs lean inward, so
# the visible ends are the two brackets that carry the CELLs, x = +-center_to_center / 2 (seen on CAONNYQ within 3 px). These points never enter the fit: they measure how far the camera, fitted
# to the floor only, misplaces heights.
_GAME = json.loads((Path(__file__).resolve().parents[3] / "data/field/game_3d.json").read_text())["hive"]
PIVOT_Z_IN = float(_GAME["pivot_z_in"])
AXIS_X = float(_GAME["center_to_center_x_in"]) / 2
AXIS_CHECK = [("pivot_left", (-AXIS_X, 0.0, PIVOT_Z_IN)), ("pivot_mid", (0.0, 0.0, PIVOT_Z_IN)),
              ("pivot_right", (AXIS_X, 0.0, PIVOT_Z_IN))]
# Since 2026-12-03 the window asks for the crossbar instead: the axis is a rod usually hidden by the HIVEs (Allen). A beam
# point is any spot on the crossbar's near top edge (front face meets top face; seen from above and from below): only its distance from that line counts. Older entries hold pivot_* clicks.
BEAM_Z_IN = float(_GAME["crossbar_top_z_in"])
BEAM_Y_IN = float(_GAME["crossbar_near_y_in"])
BEAM_CHECK = [("beam_1", (-8.0, BEAM_Y_IN, BEAM_Z_IN)), ("beam_2", (0.0, BEAM_Y_IN, BEAM_Z_IN)), ("beam_3", (8.0, BEAM_Y_IN, BEAM_Z_IN))]
BEAM_LABELS = [l for l, _ in BEAM_CHECK]
AXIS_OF = dict(AXIS_CHECK + BEAM_CHECK)

# Short marking list (Allen, 2026-12-02: "do we really need to mark all of this"). 14 floor points spread over the
# field: far corners, side walls at the halfway line and at y -48, the 4 HIVE feet, 3 near-field tile crossings, the
# near wall centre (near points matter most: far points bunch together in perspective). Then the 3 axle check points. The full CATALOGUE stays available with
# mark_ref.py --full.
# Checked on the 4 CNSHQ references: the 7 of these they contain reproduce the full fit to a median 1.6-2.5 px, but
# 15-36 px at the near wall (y -72), which no marked point reached; so the near side walls and the near wall centre
# are in the list too (skip them when hidden).
SHORT_LABELS = ["far_L", "far_R", "L_0", "R_0", "hive_fL", "hive_fR", "hive_nL", "hive_nR",
                "L_m48", "R_m48", "m48_m48", "0_m48", "p48_m48", "near_0"]


# Wall points (2026-12-03): any spot along a wall's foot, where no seam shows. They enter the fit with one residual each
# (fit_marks.WALLS); they never count towards MIN_POINTS.
WALL_LABELS = [f"{w}_{n}" for n in (1, 2, 3) for w in ("wall_left", "wall_right")] + ["wall_far_1", "wall_far_2"]


def wall_of(label: str) -> str | None:
    """"wall_left_2" -> "wall_left"; None when it is not a wall point."""
    w = label.rsplit("_", 1)[0]
    return w if w in WALLS else None


def make_walls(clicks: dict[str, tuple[float, float]]) -> list[dict]:
    """The wall points among the clicks, refs.json form."""
    return [{"img": [round(float(v), 1) for v in clicks[l]], "wall": wall_of(l), "label": l} for l in sorted(clicks) if wall_of(l)]


def split_clicks(clicks: dict[str, tuple[float, float]]) -> tuple[dict, dict]:
    """(floor clicks, axis check clicks); wall points are in neither (make_walls)."""
    return ({k: v for k, v in clicks.items() if k not in AXIS_OF and not wall_of(k)}, {k: v for k, v in clicks.items() if k in AXIS_OF})


def hive_check(cam_params, axis_clicks: dict[str, tuple[float, float]], img_shape=(720, 1280), lens: Lens = PLAIN) -> dict | None:
    """Clicked axle points against the camera's projection of them; a beam point against the nearest spot of the crossbar line. err_px is the image distance; err_in_height is
    the vertical image error divided by the pixels per inch of height at that point (projection of z and z + 1 in).
    None when no axle point was clicked or there is no camera."""
    from .project_game import project_points_3d
    if cam_params is None or not axis_clicks:
        return None
    rows = []
    for lab, xy in axis_clicks.items():
        X = np.array(AXIS_OF[lab], dtype=np.float64)
        if lab in BEAM_LABELS:
            t = np.linspace(-AXIS_X, AXIS_X, 2001)
            line = to_native(project_points_3d(cam_params, np.c_[t, 0 * t + BEAM_Y_IN, 0 * t + BEAM_Z_IN], img_shape), lens)
            X[0] = t[np.argmin(np.linalg.norm(line - np.asarray(xy, dtype=np.float64), axis=1))]
        pr, up = project_points_3d(cam_params, np.stack([X, X + [0.0, 0.0, 1.0]]), img_shape)
        pr, up = to_native(pr, lens), to_native(up, lens)
        px_per_in = float(np.linalg.norm(up - pr))
        d = np.asarray(xy, dtype=np.float64) - pr
        rows.append({"label": lab, "xyz_in": [round(v, 3) for v in X], "img": [round(float(v), 1) for v in xy],
                     "projected": [round(float(v), 1) for v in pr], "err_px": round(float(np.linalg.norm(d)), 1),
                     "err_in_height": round(float(abs(d[1]) / px_per_in), 2) if px_per_in > 0 else None})
    return {"points": rows, "max_err_px": max(r["err_px"] for r in rows),
            "max_err_in_height": max((r["err_in_height"] or 0.0) for r in rows),
            "note": "axle (HIVE pivot) or crossbar top edge (beam_*) clicked against the floor-only camera; not used in the fit"}


def make_points(clicks: dict[str, tuple[float, float]]) -> list[dict]:
    """refs.json points from {label: (x, y)} image clicks; labels outside the catalogue are refused; catalogue order."""
    bad = sorted(set(clicks) - set(FIELD_OF))
    if bad:
        raise ValueError(f"unknown point labels {bad}")
    return [{"img": [round(float(clicks[l][0]), 1), round(float(clicks[l][1]), 1)], "field": list(FIELD_OF[l]), "label": l}
            for l, _ in CATALOGUE if l in clicks]


class MarkError(ValueError):
    """A marked-point set that cannot become a reference; `labels` are the points to re-mark (may be empty)."""

    def __init__(self, msg: str, labels: list[str] | None = None, H: list | None = None, lens: Lens = PLAIN):
        super().__init__(msg)
        self.labels = labels or []
        self.lens = lens
        self.H = H  # the fit without those points, to show every point's error; None when there is no fit


def prefill_clicks(H_img2field: np.ndarray, img_shape: tuple[int, int] = (720, 1280), rows: tuple[int, int | None] = (0, None)) -> dict[str, tuple[float, float]]:
    """Catalogue points projected into the image through a coarse H (e.g. from the pose model); only those inside the image and the field `rows` (params.rows_from_band: no guess under the overlay bar)."""
    h, w = img_shape
    lo, hi = rows[0], h if rows[1] is None else rows[1]
    out = {}
    for label, xy in CATALOGUE:
        x, y = to_image(H_img2field, xy)
        if 0 <= x < w and lo <= y < hi:
            out[label] = (float(x), float(y))
    return out


def fit_marked(points: list[dict], base: Lens = PLAIN, walls: list[dict] = ()) -> dict:
    """Image->field H from marked points (least squares in image px; with the lens bend `lens_k` when the clicks show one: fit_marks.fit_auto) with its error report.

    Refuses fewer than MIN_POINTS points, points that are all collinear, and fits with a point off by more than LIMIT_PX
    (a person marked something wrong: redo that point rather than keep a fit that ignores it).
    """
    if len(points) < MIN_POINTS:
        raise MarkError(f"need at least {MIN_POINTS} marked points, got {len(points)}")
    f = np.array([p["field"] for p in points], dtype=np.float64)
    if np.linalg.matrix_rank(f - f.mean(axis=0), tol=1e-6) < 2:
        raise MarkError("marked points are collinear")
    r = fit_auto(points, base, walls)
    if worst_px(r) > LIMIT_PX:
        bad, rest = blame(points, LIMIT_PX, base, walls)
        if not bad:  # the fit without the dropped points meets them too: name the worst of the full fit
            e = r["point_errors_px"] + [abs(x) for x in r.get("wall_errors_px", [])]
            bad, rest = [[*points, *walls][int(np.argmax(e))]["label"]], r
        raise MarkError(f"{len(bad)} marked point(s) disagree with the rest (error > {LIMIT_PX:g} px): {bad}; move them", bad, rest["H"], lens_of(rest))
    return r


def camera_for_floor_h(H: np.ndarray, img_shape: tuple[int, int], *, variant: str = "ppx", max_rms_px: float = 0.5) -> dict | None:
    """Pinhole camera whose floor homography is H: focal length, rotation, translation, horizontal principal point (variant "ppx").

    Starts at camera_from_h and refines against a 5x5 tile-seam grid projected through H. A homography has 8 degrees of
    freedom and "ppx" has 8, so it reproduces H exactly (measured 2e-13 px on the CNSHQ1 reference H); the centred "pinhole"
    variant left 1.7 px. Only floor points constrain the camera, so heights above the floor (the HIVE box) rest on
    square pixels and a vertical principal point at the image centre: check the HIVE drawing by eye (render.render_check).
    Returns None if no camera exists or the fit leaves more than max_rms_px on the grid.
    """
    H = np.asarray(H, dtype=np.float64)
    grid = np.array([[x, y] for x in GRID_IN for y in GRID_IN], dtype=np.float64)
    g0 = to_image(H, grid)
    fit = fit_camera(img_shape, H, {}, [None, None], None, g0, grid, 0.0, prior_w=1.0, variant=variant)
    if fit is None:
        return None
    Hc, info = fit
    rms = float(np.sqrt(np.mean((to_image(Hc, grid) - g0) ** 2)))
    if not np.isfinite(rms) or rms > max_rms_px:
        return None
    return {"params": info["params"], "f_px": info["f_px"], "position_in": info["position_in"], "variant": variant,
            "source": "floor H only (marked reference composed with the clip alignment)", "grid_rms_px": round(rms, 3)}


def make_entry(*, event: str, day: str, view: str, plate_rel: str, points: list[dict], band: tuple[int, int],
               marked_by: str, plate_source: str, image_size=(1280, 720), date: str | None = None,
               extra_events: list[str] | None = None, hive_check: dict | None = None, base: Lens = PLAIN, mirrored: bool = False, walls: list[dict] = ()) -> dict:
    """The refs.json entry: marked points, fitted H and its errors, provenance. `plate_rel` is relative to data/field."""
    r = fit_marked(points, base, walls)
    extra = {"hive_check": hive_check} if hive_check else {}
    if walls:
        extra["walls"] = list(walls)
    if mirrored:
        extra["mirrored"] = True
    return {**extra, 
        "name": f"{event}_{day}_{view}", "day": day, "view": view, "plate": plate_rel, "source": "marked",
        "marked_by": marked_by, "marked_date": date or _dt.date.today().isoformat(), "plate_source": plate_source,
        "image_size": list(image_size), "points": points, **r,
        "overlay_band": list(band), "events": [event, *(extra_events or [])],
    }


def append_ref(refs_path: Path, entry: dict, *, replace: bool = False) -> None:
    """Add `entry` to refs.json; an existing entry of the same name is only replaced with replace=True."""
    data = json.loads(Path(refs_path).read_text())
    names = [r["name"] for r in data["refs"]]
    if entry["name"] in names:
        if not replace:
            raise ValueError(f"reference {entry['name']} already exists in {refs_path}; use --replace to overwrite it")
        data["refs"][names.index(entry["name"])] = entry
    else:
        data["refs"].append(entry)
    Path(refs_path).write_text(json.dumps(data, indent=1) + "\n")


class Session:
    """The order of questions and the answers of one marking run (no window code, so it can be tested).

    place(xy) answers the current label and moves on; skip() records "not visible" and moves on; back() goes to the
    previous label and keeps its answer so it can be replaced; accept() keeps a pre-filled answer. `prefill` is a
    {label: xy} start (pose model); a pre-filled label must still be confirmed (accept), replaced (place) or skipped.
    """

    def __init__(self, prefill: dict[str, tuple[float, float]] | None = None, labels: list[str] | None = None):
        self.labels = list(labels) if labels is not None else [l for l, _ in CATALOGUE] + BEAM_LABELS
        self.clicks: dict[str, tuple[float, float]] = {}
        self.guess = dict(prefill or {})
        self.skipped: set[str] = set()
        self.i = 0

    @property
    def label(self) -> str | None:
        return self.labels[self.i] if self.i < len(self.labels) else None

    @property
    def finished(self) -> bool:
        return self.i >= len(self.labels)

    @property
    def ready(self) -> bool:
        return sum(1 for l in self.clicks if l in FIELD_OF) >= MIN_POINTS

    def _next(self) -> None:
        self.i = min(self.i + 1, len(self.labels))

    def place(self, xy) -> None:
        if self.finished:
            raise ValueError("all labels answered")
        self.clicks[self.label] = (float(xy[0]), float(xy[1]))
        self.skipped.discard(self.label)
        self._next()

    def accept(self) -> bool:
        """Keep the pre-filled position of the current label. False if there is none."""
        if self.finished or self.label not in self.guess:
            return False
        self.place(self.guess[self.label])
        return True

    def skip(self) -> None:
        if self.finished:
            raise ValueError("all labels answered")
        self.clicks.pop(self.label, None)
        self.skipped.add(self.label)
        self._next()

    def back(self) -> None:
        self.i = max(0, self.i - 1)

    def nearest(self, xy, radius: float, skip_asked: bool = True) -> str | None:
        """The placed label closest to xy within radius px (to pick it up for dragging), else None. The label being
        asked is left out: after b, a click near its old spot re-places it (skip_asked=False, the preview: every point can be picked)."""
        best, bd = None, radius
        for lab, (x, y) in self.clicks.items():
            if skip_asked and lab == self.label:
                continue
            d = float(np.hypot(x - xy[0], y - xy[1]))
            if d <= bd:
                best, bd = lab, d
        return best

    def move(self, label: str, xy) -> None:
        """Drag an already placed point to xy; the question order does not change."""
        if label not in self.clicks:
            raise KeyError(label)
        self.clicks[label] = (float(xy[0]), float(xy[1]))

    def goto(self, label: str) -> None:
        self.i = self.labels.index(label)
