"""Registration of a clip plate against a hand-marked reference plate (SIFT, RANSAC, ECC). The reference is final.

Ported unchanged in method from the archive: /Users/allen/Desktop/ftcscout, branch rewrite,
commit 82a12cccfd53089386c2821eab5b8f181e6be511, file src/ftcscout/field.py (L251-290, L364-415, L1011-1124; register_plate is new (it is the per-plate body of cmd_register, L1252-1280)).
Changes (2026-12-01, Allen's semi-automatic decision): the reference's marked points are the truth. Clip H = reference H
composed with the SIFT/ECC plate-to-plate alignment; no line refinement and no near-rail step move it (the archive ran
refine_homography_lines after the alignment; on the reference plate itself that moved the marked points by 25-55 px max,
see tests/field/test_final.py). ECC never falls back silently: a failed or disagreeing ECC is status manual.
Changes: the overlay rows (archive global _ROWS) are the explicit argument `rows`; venue constants come
from FieldParams (data/field/params.json). Everything else is the archive text.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .geometry import FIELD_HALF, HIVE_HALF_X, HIVE_HALF_Y, _apply_homography, check_field_homography, to_image
from .lens import PLAIN, lens_of, straight_rows, straighten_image
from .params import FieldParams, Rows, band_from_box, lohi, rows_from_band
from .refine import refine_homography_lines


def make_sift(p: FieldParams) -> "cv2.SIFT":
    return cv2.SIFT_create(nfeatures=0, contrastThreshold=p.sift_contrast_threshold, edgeThreshold=p.sift_edge_threshold)


def build_field_mask(H: np.ndarray, shape: tuple[int, int], rows: Rows, p: FieldParams) -> np.ndarray:
    """Build a uint8 (0/255) mask covering the field floor, perimeter walls, flowers, and hive frame."""
    h, w = shape
    lo, hi = lohi(rows, h)
    mask = np.zeros((h, w), dtype=np.uint8)

    # 1. Floor + perimeter walls (margin of 6 in outside [-72, 72])
    floor_poly = np.array([
        [-FIELD_HALF - 6, FIELD_HALF + 6],
        [FIELD_HALF + 6, FIELD_HALF + 6],
        [FIELD_HALF + 6, -FIELD_HALF - 6],
        [-FIELD_HALF - 6, -FIELD_HALF - 6],
    ], dtype=np.float64)
    img_poly = to_image(H, floor_poly)
    # Also extend upward by ~42 px to include clear walls, top rail, and flowers
    wall_poly = img_poly.copy()
    wall_poly[:2, 1] -= p.mask_wall_rise_far_px  # far edge rises ~42 px
    wall_poly[2:, 1] -= p.mask_wall_rise_near_px  # near edge rises ~25 px
    cv2.fillPoly(mask, [np.round(img_poly).astype(np.int32)], 255)
    cv2.fillPoly(mask, [np.round(wall_poly).astype(np.int32)], 255)

    # 2. Central HIVE frame (legs + BIOBUZZ sign + frame)
    hive_base = np.array([
        [-HIVE_HALF_X - 4, HIVE_HALF_Y + 4],
        [HIVE_HALF_X + 4, HIVE_HALF_Y + 4],
        [HIVE_HALF_X + 4, -HIVE_HALF_Y - 4],
        [-HIVE_HALF_X - 4, -HIVE_HALF_Y - 4],
    ], dtype=np.float64)
    hive_img = to_image(H, hive_base)
    x0 = max(0, int(np.floor(hive_img[:, 0].min())) - 15)
    x1 = min(w, int(np.ceil(hive_img[:, 0].max())) + 15)
    y1 = min(h, int(np.ceil(hive_img[:, 1].max())) + 10)
    # Hive structure rises ~180 px above its far feet in 720p view
    y0 = max(lo, int(np.floor(hive_img[:, 1].min())) - p.mask_hive_rise_px)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = 255

    # Always exclude score overlay
    mask[:lo, :] = 0
    mask[hi:, :] = 0
    return mask


def prepare_ref(ref: dict, p: FieldParams, base_dir: Path = Path(".")) -> dict:
    """Read a reference plate and detect its SIFT features inside its field mask. ref['overlay_band'] is the bar band of the reference plate."""
    if ref.get("source") != "marked":
        raise ValueError(f"reference {ref.get('name')} has source {ref.get('source')!r}: only hand-marked references are final")
    plate_path = Path(ref["plate"])
    if not plate_path.is_absolute() and not plate_path.exists():
        plate_path = base_dir / plate_path
    img = cv2.imread(str(plate_path))
    if img is None:
        raise FileNotFoundError(f"Reference plate not found: {plate_path}")
    lens = lens_of(ref)
    gray = straighten_image(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), lens)
    H_ref = np.asarray(ref["H"], dtype=np.float64)
    rows = straight_rows(rows_from_band(tuple(ref["overlay_band"]), gray.shape[0]), lens, gray.shape)
    mask = build_field_mask(H_ref, gray.shape, rows, p)

    sift = make_sift(p)
    kp, desc = sift.detectAndCompute(gray, mask)
    return {
        "name": ref["name"],
        "day": ref.get("day"),
        "view": ref.get("view"),
        "H": H_ref,
        "points": ref.get("points", []),
        "marked_by": ref.get("marked_by"),
        "gray": gray,
        "mask": mask,
        "kp": kp,
        "desc": desc,
        "bg_hist": background_hist(img, p),
        "rows": rows,
        "lens": lens,
    }


def background_hist(plate_bgr: np.ndarray, p: FieldParams) -> np.ndarray:
    """Hue-saturation histogram of the background band above the far wall."""
    band = cv2.cvtColor(plate_bgr[p.bg_band_rows[0]:p.bg_band_rows[1]], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([band], [0, 1], None, [30, 16], [0, 180, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def choose_field(plate_bgr: np.ndarray, refs: list[dict], p: FieldParams) -> tuple[str | None, float]:
    """Which physical field (ref "view") a plate shows, from the background; None if unclear.

    The two fields share geometry but not background (one has a black backdrop, the other a red
    curtain). SIFT inlier counts pick the wrong field on playoff views, which differ from the qual
    references; the background does not (71/71 quals agree with odd/even field alternation).
    """
    views = {}
    hist = background_hist(plate_bgr, p)
    for r in refs:
        sc = float(cv2.compareHist(hist, r["bg_hist"], cv2.HISTCMP_CORREL))
        views[r["view"]] = max(sc, views.get(r["view"], -1.0))
    if len(views) < 2:
        return (next(iter(views)) if views else None), 0.0
    ranked = sorted(views.items(), key=lambda kv: -kv[1])
    margin = ranked[0][1] - ranked[1][1]
    return (ranked[0][0] if margin >= p.bg_min_margin else None), round(margin, 3)



def register_to_ref(
    clip_gray: np.ndarray,
    ref_data: dict,
    sift: cv2.SIFT,
    rows: Rows,
    p: FieldParams,
    use_ecc: bool = True,
) -> dict:
    """Register a clip's gray plate to one prepared reference; H = reference H @ plate-to-plate alignment (final).

    Self-check (all in data/field/params.json): SIFT inliers >= min_inliers, median RANSAC error, ECC converged with
    correlation >= final_min_ecc_cc, SIFT-only and ECC-refined alignments within final_max_sift_ecc_px at three
    image points, geometry plausible. Any failure returns ok False with a reason (the caller writes status manual).
    """
    # A reference with a lens is matched in straight px: H and the plate-to-plate homography hold only there.
    lens = ref_data.get("lens", PLAIN)
    clip_gray = straighten_image(clip_gray, lens)
    rows = straight_rows(rows, lens, clip_gray.shape)
    h, w = clip_gray.shape
    lo, hi = lohi(rows, h)
    # Detect features on clip everywhere below the scoreboard overlay
    clip_mask = np.zeros((h, w), dtype=np.uint8)
    clip_mask[lo:hi, :] = 255
    kp_clip, desc_clip = sift.detectAndCompute(clip_gray, clip_mask)

    base_fail = {
        "ref": ref_data["name"],
        "ok": False,
        "inliers": 0,
        "matches": 0,
        "median_error_px": None,
        "ecc_cc": None,
        "sift_ecc_px": None,
        "H": None,
    }

    if desc_clip is None or ref_data["desc"] is None or len(kp_clip) < 8 or len(ref_data["kp"]) < 8:
        return {**base_fail, "reason": "too few SIFT keypoints"}

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    raw_matches = matcher.knnMatch(desc_clip, ref_data["desc"], k=2)
    good = [m for pair in raw_matches if len(pair) == 2 for m, n in [pair] if m.distance < p.match_ratio * n.distance]
    if len(good) < 8:
        return {**base_fail, "matches": len(good), "reason": f"too few good matches ({len(good)})"}

    src_pts = np.float32([kp_clip[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([ref_data["kp"][m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H_c2r, inlier_mask = cv2.findHomography(
        src_pts, dst_pts, cv2.RANSAC, ransacReprojThreshold=p.ransac_reproj_px, maxIters=5000, confidence=0.999
    )
    if H_c2r is None or inlier_mask is None:
        return {**base_fail, "matches": len(good), "reason": "RANSAC failed"}

    inl = inlier_mask.ravel().astype(bool)
    n_inliers = int(inl.sum())
    if n_inliers < p.min_inliers:
        return {**base_fail, "matches": len(good), "inliers": n_inliers, "reason": f"few inliers ({n_inliers} < {p.min_inliers})"}

    # Reprojection error in ref image pixels on inliers
    proj = cv2.perspectiveTransform(src_pts[inl], H_c2r).reshape(-1, 2)
    errs = np.linalg.norm(proj - dst_pts[inl].reshape(-1, 2), axis=1)
    med_err = float(np.median(errs))
    if med_err > p.max_median_err_px:
        return {
            **base_fail,
            "matches": len(good),
            "inliers": n_inliers,
            "median_error_px": round(med_err, 3),
            "reason": f"large reprojection error ({med_err:.2f} px > {p.max_median_err_px})",
        }

    # ECC refinement inside the reference field mask. No silent fallback to the SIFT-only alignment.
    ecc_cc = None
    sift_ecc_px = None
    H_sift_c2r = H_c2r
    if use_ecc:
        if clip_gray.shape != ref_data["gray"].shape:
            return {**base_fail, "matches": len(good), "inliers": n_inliers, "reason": f"plate size {clip_gray.shape} differs from the reference {ref_data['gray'].shape}"}
        warp_r2c = np.linalg.inv(H_c2r).astype(np.float32)
        warp_r2c /= warp_r2c[2, 2]
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4)
        try:
            cc, warp_refined = cv2.findTransformECC(
                ref_data["gray"], clip_gray, warp_r2c, cv2.MOTION_HOMOGRAPHY, criteria, ref_data["mask"], 1
            )
        except cv2.error as e:
            return {**base_fail, "matches": len(good), "inliers": n_inliers, "median_error_px": round(med_err, 3),
                    "reason": f"ECC did not converge (camera moved or view differs): {str(e).splitlines()[0][:80]}"}
        H_c2r_ecc = np.linalg.inv(warp_refined.astype(np.float64))
        H_c2r_ecc /= H_c2r_ecc[2, 2]
        test_pts = np.array([[w * 0.25, h * 0.5], [w * 0.75, h * 0.5], [w * 0.5, h * 0.8]], dtype=np.float64)
        sift_ecc_px = float(np.max(np.linalg.norm(
            _apply_homography(H_c2r_ecc, test_pts) - _apply_homography(H_c2r, test_pts), axis=1
        )))
        part = {**base_fail, "matches": len(good), "inliers": n_inliers, "median_error_px": round(med_err, 3),
                "ecc_cc": round(float(cc), 4) if np.isfinite(cc) else None, "sift_ecc_px": round(sift_ecc_px, 2)}
        if not np.isfinite(cc) or cc < p.final_min_ecc_cc:
            return {**part, "reason": f"ECC correlation {cc:.3f} < {p.final_min_ecc_cc}"}
        if sift_ecc_px > p.final_max_sift_ecc_px:
            return {**part, "reason": f"SIFT and ECC disagree by {sift_ecc_px:.1f} px > {p.final_max_sift_ecc_px}"}
        H_c2r = H_c2r_ecc
        ecc_cc = round(float(cc), 4)
        sift_ecc_px = round(sift_ecc_px, 2)

    H_total = ref_data["H"] @ H_c2r
    if abs(H_total[2, 2]) > 1e-12:
        H_total = H_total / H_total[2, 2]
    H_sift = ref_data["H"] @ H_sift_c2r
    H_sift = H_sift / H_sift[2, 2]

    bad_reason = check_field_homography(H_total, clip_gray.shape, rows)
    if bad_reason is not None:
        return {
            **base_fail,
            "matches": len(good),
            "inliers": n_inliers,
            "median_error_px": round(med_err, 3),
            "ecc_cc": ecc_cc,
            "sift_ecc_px": sift_ecc_px,
            "reason": bad_reason,
        }

    out = {
        "ref": ref_data["name"],
        "ok": True,
        "reason": None,
        "inliers": n_inliers,
        "matches": len(good),
        "median_error_px": round(med_err, 3),
        "ecc_cc": ecc_cc,
        "sift_ecc_px": sift_ecc_px,
        "H": H_total.tolist(),
        "H_sift": H_sift.tolist(),
        "final": True,
        "lens_k": lens.k,
        "aspect": lens.aspect,
        "centre_y": lens.cy,
        "marked_by": ref_data.get("marked_by"),
    }
    return out


def register_plate(plate_bgr: np.ndarray, refs: list[dict], band: tuple[int, int] | None, p: FieldParams) -> dict:
    """Register one clip plate against prepared hand-marked references (prepare_ref). `band` = excluded bar rows of THIS plate.

    Per-plate body of the archive's cmd_register (L1255-1285): attempt every reference, prefer an
    attempt on the field the background shows (choose_field), best by (inliers, -median error).
    New here: the reference is final (see module docstring), the camera is fitted to the resulting floor H
    (ftc_stats.field.marked.camera_for_floor_h), and every failure is status "manual" with a `reason` and H None.
    When the background names a field and no reference of that field matched, the clip is manual: a match to the
    other field's reference is not used.
    """
    from .marked import camera_for_floor_h

    if not refs:
        return {"status": "manual", "reason": "no reference plates for this venue", "ok": False, "H": None}
    rows = rows_from_band(band, plate_bgr.shape[0])
    clip_gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    sift = make_sift(p)
    attempts = [register_to_ref(clip_gray, r, sift, rows, p) for r in refs]
    ok_attempts = [a for a in attempts if a["ok"]]
    field_bg, field_margin = choose_field(plate_bgr, refs, p)
    view_of = {r["name"]: r["view"] for r in refs}
    pool = [a for a in ok_attempts if field_bg is None or view_of[a["ref"]] == field_bg]
    if pool:
        best = max(pool, key=lambda a: (a["inliers"], -(a["median_error_px"] or 999.0)))
    else:
        cand = [a for a in attempts if field_bg is None or view_of[a["ref"]] == field_bg] or attempts
        best = max(cand, key=lambda a: (a["inliers"], a["matches"]))
    res = {"overlay_band": list(band) if band is not None else None, **best,
           "field": field_bg or (view_of.get(best["ref"]) if best.get("ref") else None),
           "field_by": "background" if field_bg else "sift", "field_margin": field_margin}
    if not res["ok"]:
        why = res.get("reason")
        if ok_attempts:
            why = f"only a reference of another field matched ({ok_attempts[0]['ref']}); background says {field_bg}"
        res.update(status="manual", reason=f"no reference matched: {why}", H=None)
        return res
    cam = camera_for_floor_h(np.asarray(res["H"], dtype=np.float64), plate_bgr.shape[:2])
    if cam is None:
        res.update(status="manual", reason="camera fit to the registered floor H failed", H=None)
        return res
    res["camera"] = cam
    res.update(status="ok", reason=None)
    return res


def select_refs(refs: list[dict], event: str, day: str | None = None) -> list[dict]:
    """References that cover `event` (ref['events']); of those, the ones of `day` if any (archive cmd_register L1232-1233)."""
    cover = [r for r in refs if event in r.get("events", [])]
    day_refs = [r for r in cover if day is not None and r.get("day") == day]
    return day_refs or cover


def register_clip_plate(plate_bgr: np.ndarray, event: str, band: tuple[int, int] | None, p: FieldParams,
                        refs: list[dict] | None = None, day: str | None = None, **kw) -> dict:
    """The entry point for a clip: references are chosen by event, so a venue without a reference is never fitted.

    A clip of an event no reference covers returns status "manual" with the reason. This check is new: the
    archive method itself has no venue check (see data/field/refs.json _provenance.events_note).
    """
    from .params import load_refs

    raw = load_refs() if refs is None else refs
    use = select_refs(raw, event, day)
    if not use:
        covered = sorted({e for r in raw for e in r.get("events", [])})
        return {"status": "manual", "ok": False, "H": None, "overlay_band": list(band) if band is not None else None,
                "reason": f"no reference plate covers event {event} (references cover {covered}); add a reference for this venue"}
    if any(r.get("mirrored") for r in use):
        return {"status": "manual", "ok": False, "H": None, "overlay_band": list(band) if band is not None else None,
                "reason": f"the feed of event {event} is mirrored left to right: field y is flipped and signs read backwards; not supported yet"}
    return register_plate(plate_bgr, [prepare_ref(r, p) for r in use], band, p, **kw)


def register_from_init(
    plate_bgr: np.ndarray,
    H_init: np.ndarray,
    band: tuple[int, int] | None,
    p: FieldParams,
    *,
    init_source: str = "pose",
    refine_kw: dict | None = None,
) -> dict:
    """Register one clip plate from an initial coarse homography (zero-click pose or 4-click fallback).

    Validates geometry on `H_init`, then runs the same wall-line + near-rail + camera refinement as
    SIFT-seeded registration. Returns status 'ok' only when line refinement succeeds.
    """
    H0 = np.asarray(H_init, dtype=np.float64)
    if H0.shape != (3, 3) or abs(H0[2, 2]) <= 1e-12:
        return {"status": "manual", "ok": False, "H": None, "init_source": init_source,
                "overlay_band": list(band) if band is not None else None, "reason": "invalid initial homography"}
    H0 = H0 / H0[2, 2]
    rows = rows_from_band(band, plate_bgr.shape[0])
    clip_gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    bad = check_field_homography(H0, clip_gray.shape, rows)
    if bad is not None:
        return {"status": "manual", "ok": False, "H": None, "H_init": H0.tolist(), "init_source": init_source,
                "overlay_band": list(band) if band is not None else None, "reason": f"bad initial homography: {bad}"}
    ref_info = refine_homography_lines(clip_gray, H0, rows, p, **(refine_kw or {}))
    out = {"overlay_band": list(band) if band is not None else None, "init_source": init_source,
           "H_init": H0.tolist(), "ok": True, **ref_info}
    if out.get("refine") != "ok":
        out.update(status="manual", ok=False, H=None,
                   reason=f"line refinement failed ({out.get('refine_reason')}); initial H kept in H_init")
    else:
        out.update(status="ok", reason=None)
    return out
