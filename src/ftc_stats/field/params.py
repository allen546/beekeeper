"""Venue constants and the overlay band of the field registration, as data.

New module (not in the archive). The archive (/Users/allen/Desktop/ftcscout, branch rewrite, commit
82a12cccfd53089386c2821eab5b8f181e6be511, src/ftcscout/field.py) kept these as module constants and one
global (`_ROWS`, set by `set_overlay`). Here the constants load from data/field/params.json (each with
its archive source) and the overlay band is an explicit argument of every function that needs it.

Canvas: all pixel values are on the 1280x720 analysis canvas of ftc_stats.stage1.video.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

FIELD_DATA = Path(__file__).resolve().parents[3] / "data" / "field"

# (lo, hi): image rows [lo, hi) that may hold field features. hi None = image height.
Rows = tuple[int, "int | None"]
# (b0, b1): image rows [b0, b1) covered by the match bar (scoreboard overlay).
Band = tuple[int, int]


def rows_from_band(band: Band | None, h: int = 720) -> Rows:
    """Allowed rows from the excluded band: bar at the top -> (b1, None); at the bottom -> (0, b0); None -> all rows.

    A band in the middle of the frame is refused: the field would be split in two.
    """
    if band is None:
        return (0, None)
    b0, b1 = int(band[0]), int(band[1])
    if not 0 <= b0 < b1 <= h:
        raise ValueError(f"bad overlay band {band} for height {h}")
    if b0 <= 0:
        return (b1, None)
    if b1 >= h:
        return (0, b0)
    raise ValueError(f"overlay band {band} is neither at the top nor at the bottom of a {h}-row frame")


def band_from_box(box, h: int = 720, pad: int = 2, title_px: int = 0) -> Band:
    """Excluded band from the located clock box (ftc_stats.stage1.locate.Box): its rows plus pad, out to the frame edge nearest it.

    A bottom bar has a title strip of `title_px` rows (event name, match number) above the clock box rows."""
    top, bot = box.y, box.y + box.h
    if (top + bot) / 2 < h / 2:
        return (0, min(h, bot + pad))
    return (max(0, top - pad - title_px), h)


@dataclass(frozen=True)
class FieldParams:
    min_inliers: int
    max_median_err_px: float
    final_min_ecc_cc: float
    final_max_sift_ecc_px: float
    sift_contrast_threshold: float
    sift_edge_threshold: int
    match_ratio: float
    ransac_reproj_px: float
    refine_min_sides: int
    refine_max_rms_px: float
    refine_max_in_image_shift_px: float
    rail_height_in: float
    rail_min_pts: int
    rail_search_y0: int
    rail_search_x0: int
    rail_search_x1: int
    rail_search_step: int
    cam_max_rms_px: float
    cam_variant: str
    cam_fixed_extras: tuple
    near_anchors_fld: tuple
    near_anchor_w: float
    hybrid_max_agree_px: float
    hybrid_agree_min_y_in: float
    bg_band_rows: tuple
    bg_min_margin: float
    mask_wall_rise_far_px: float
    mask_wall_rise_near_px: float
    mask_hive_rise_px: int
    wall_radius: float
    wall_step: float
    wall_n: int
    wall_tmin: float
    wall_tmax: float
    wall_min_grad: float
    wall_floor_min: float
    wall_min_contrast: float
    band_pad_px: int
    band_bottom_title_px: int


def load_params(path: str | Path | None = None) -> FieldParams:
    """Load data/field/params.json (or `path`). Every dataclass field must be present, and every entry must carry a source."""
    path = Path(path) if path else FIELD_DATA / "params.json"
    raw = json.loads(path.read_text())["params"]
    names = {f.name for f in fields(FieldParams)}
    if set(raw) != names:
        raise ValueError(f"{path}: params differ from FieldParams: missing {sorted(names - set(raw))}, extra {sorted(set(raw) - names)}")
    vals = {}
    for k, v in raw.items():
        if not v.get("source"):
            raise ValueError(f"{path}: param {k} has no source")
        x = v["value"]
        vals[k] = tuple(tuple(r) if isinstance(r, list) else r for r in x) if isinstance(x, list) else x
    return FieldParams(**vals)


def load_refs(path: str | Path | None = None) -> list[dict]:
    """Reference list from data/field/refs.json (or `path`); each ref's 'plate' is resolved next to the file."""
    path = Path(path) if path else FIELD_DATA / "refs.json"
    data = json.loads(path.read_text())
    refs = data["refs"] if isinstance(data, dict) else data
    out = []
    for r in refs:
        r = dict(r)
        p = Path(r["plate"])
        r["plate"] = str(p if p.is_absolute() else path.parent / p)
        out.append(r)
    return out


def lohi(rows: Rows, h: int) -> tuple[int, int]:
    """Allowed row range [lo, hi) for an image of height h (archive: _lo(), _hi(h))."""
    return rows[0], (h if rows[1] is None else min(h, rows[1]))
