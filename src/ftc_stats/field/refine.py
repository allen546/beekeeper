"""Line refinement of a registration: wall lines, HIVE feet, near rail, camera, hybrid.

Ported unchanged in method from the archive: /Users/allen/Desktop/ftcscout, branch rewrite,
commit 82a12cccfd53089386c2821eab5b8f181e6be511, file src/ftcscout/field.py (L84-95 (guard points), L785-1008).
Changes: the overlay rows (archive global _ROWS) are the explicit argument `rows`; venue constants come
from FieldParams (data/field/params.json). Everything else is the archive text.
"""
from __future__ import annotations

import cv2
import numpy as np

from .camera import fit_camera, _lm as lm
from .edges import _rail_vp_resid_px, find_hive_front_feet, find_near_rail, find_wall_edges, ransac_line
from .geometry import (FIELD_HALF, HIVE_FRONT_FEET, LINE_SIDES, REFINE_GUARD_POINTS_FLD, check_field_homography,
                       line_resid_px, to_image)
from .params import FieldParams, Rows, lohi


def refine_homography_lines(
    clip_gray: np.ndarray,
    H0: np.ndarray,
    rows: Rows,
    p: FieldParams,
    sides: tuple[str, ...] = LINE_SIDES,
    prior_w: float = 0.05,
    feet_w: float = 0.15,
    iters: int = 2,
    first_radius: float = 60.0,
    use_rail: bool = True,
    camera: bool = True,
    rail_height: float | None = None,
    cam_prior_w: float | None = None,
) -> dict:
    """Refine homography H0 to floor-wall boundary lines, front HIVE feet and the near rail.

    Homography stage: the rail fixes the X vanishing point. Camera stage (camera=True): refit as a
    pinhole camera with the rail at its real height, which also fixes depth near the camera.
    """
    rail_height = p.rail_height_in if rail_height is None else rail_height
    gray_raw = clip_gray.astype(np.float32)
    gray_blur = cv2.GaussianBlur(gray_raw, (0, 0), 1.0)
    H = np.asarray(H0, dtype=np.float64)
    H = H / H[2, 2]

    near_anchors = np.array(p.near_anchors_fld, dtype=np.float64)
    grid = np.array([[x, y] for x in (-48.0, 0.0, 48.0) for y in (-48.0, 0.0, 48.0)], dtype=np.float64)
    g0 = to_image(H, grid)
    corners_fld = np.array(
        [[-FIELD_HALF, FIELD_HALF], [FIELD_HALF, FIELD_HALF], [FIELD_HALF, -FIELD_HALF], [-FIELD_HALF, -FIELD_HALF]],
        dtype=np.float64,
    )
    c0 = to_image(H, corners_fld)

    line_inliers: dict[str, int] = {s: 0 for s in sides}
    edge_inlier_pts: dict[str, np.ndarray] = {}
    edge_reject_pts: dict[str, np.ndarray] = {}
    feet: list[list[float] | None] = [None, None]
    rms_px: dict[str, float] = {}
    rail = find_near_rail(gray_blur, rows, p) if use_rail else None
    rail_scale = np.sqrt(50.0 / len(rail)) if rail is not None else 0.0

    for it in range(iters):
        rad = first_radius if it == 0 else 10.0
        edge_sets: dict[str, np.ndarray] = {}
        edge_reject_pts = {}
        for s in sides:
            edges = find_wall_edges(gray_blur, H, s, rows, p, radius=rad)
            inl = ransac_line(edges)
            if inl is None or int(inl.sum()) < 12:
                line_inliers[s] = 0
                edge_reject_pts[s] = edges
                continue
            edge_sets[s] = edges[inl]
            edge_reject_pts[s] = edges[~inl]
            line_inliers[s] = int(inl.sum())

        edge_inlier_pts = edge_sets
        feet = find_hive_front_feet(gray_raw, H) if (it == iters - 1 and feet_w > 0) else [None, None]
        if not edge_sets:
            break

        def resid(hv: np.ndarray) -> np.ndarray:
            Hc = np.append(hv, 1.0).reshape(3, 3)
            parts = [line_resid_px(Hc, s, p) for s, p in edge_sets.items()]
            parts.append(prior_w * (to_image(Hc, grid) - g0).ravel())
            for p_fld, f_img in zip(HIVE_FRONT_FEET, feet):
                if f_img is not None:
                    parts.append(feet_w * (to_image(Hc, p_fld) - np.asarray(f_img, dtype=np.float64)))
            if rail is not None:
                parts.append(rail_scale * _rail_vp_resid_px(Hc, rail))
            return np.concatenate(parts)

        hv = H.ravel()[:8].copy()
        lam = 1e-3
        r = resid(hv)
        for _ in range(50):
            J = np.empty((len(r), 8), dtype=np.float64)
            for k in range(8):
                dh = 1e-6 * max(1.0, abs(hv[k]))
                hp = hv.copy()
                hp[k] += dh
                J[:, k] = (resid(hp) - r) / dh
            A = J.T @ J
            gvec = J.T @ r
            try:
                step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -gvec)
            except np.linalg.LinAlgError:
                break
            rn = resid(hv + step)
            if rn @ rn < r @ r:
                hv, r, lam = hv + step, rn, lam * 0.3
                if np.linalg.norm(step) < 1e-10 * (1.0 + np.linalg.norm(hv)):
                    break
            else:
                lam *= 10.0
                if lam > 1e8:
                    break

        H = np.append(hv, 1.0).reshape(3, 3)
        rms_px = {s: round(float(np.sqrt(np.mean(line_resid_px(H, s, p) ** 2))), 3) for s, p in edge_sets.items()}

    h, w = clip_gray.shape
    lo, hi = lohi(rows, h)
    rms_hom = rms_px

    # Homography candidates (rail, then lines only) must pass the guard against the SIFT start, which
    # catches false walls. The hybrid (homography + camera near-field anchors) must then agree with the
    # accepted homography over the visible far/mid field, and may change the near field.
    hom_cands: list[tuple[str, np.ndarray, dict]] = []
    if edge_sets:
        hom_cands.append(("homography+rail" if rail is not None else "homography", H, rms_hom))
        if rail is not None:
            def resid_nr(hv: np.ndarray) -> np.ndarray:
                Hc2 = np.append(hv, 1.0).reshape(3, 3)
                parts = [line_resid_px(Hc2, s, p) for s, p in edge_sets.items()]
                parts.append(prior_w * (to_image(Hc2, grid) - g0).ravel())
                for p_fld, f_img in zip(HIVE_FRONT_FEET, feet):
                    if f_img is not None:
                        parts.append(feet_w * (to_image(Hc2, p_fld) - np.asarray(f_img, dtype=np.float64)))
                return np.concatenate(parts)
            H_nr = np.append(lm(resid_nr, H.ravel()[:8]), 1.0).reshape(3, 3)
            rms_nr = {s: round(float(np.sqrt(np.mean(line_resid_px(H_nr, s, p) ** 2))), 3) for s, p in edge_sets.items()}
            hom_cands.append(("homography", H_nr, rms_nr))

    n_sides = sum(1 for s in sides if line_inliers[s] >= 12)
    p0 = to_image(H0, REFINE_GUARD_POINTS_FLD)
    in_h0 = (p0[:, 0] >= 0) & (p0[:, 0] < w) & (p0[:, 1] >= lo) & (p0[:, 1] < hi)

    def guard(Hcand: np.ndarray, rms: dict, max_rms: float) -> tuple[str | None, float]:
        pr = to_image(Hcand, REFINE_GUARD_POINTS_FLD)
        in_hr = (pr[:, 0] >= 0) & (pr[:, 0] < w) & (pr[:, 1] >= lo) & (pr[:, 1] < hi)
        in_img = in_h0 | in_hr
        shift = float(np.max(np.linalg.norm(pr[in_img] - p0[in_img], axis=1))) if np.any(in_img) else float("inf")
        if n_sides < p.refine_min_sides:
            return f"fewer than {p.refine_min_sides} sides found ({n_sides})", shift
        if rms and max(rms.values()) > max_rms:
            bad_s = max(rms, key=lambda k: rms[k])
            return f"side RMS > {max_rms} px ({bad_s}={rms[bad_s]:.2f})", shift
        if (not np.isfinite(shift)) or shift > p.refine_max_in_image_shift_px:
            return f"in-image points moved > {p.refine_max_in_image_shift_px:.0f} px ({shift:.1f})", shift
        return check_field_homography(Hcand, clip_gray.shape, rows), shift

    H_out = np.asarray(H0, dtype=np.float64) / H0[2, 2]
    status, model, fallback_reason, in_image_shift = "fallback", "sift", None, float("inf")
    rejected: dict[str, str] = {}
    candidates = hom_cands
    H_base = None
    for name, Hcand, rms in hom_cands:
        reason, shift = guard(Hcand, rms, p.refine_max_rms_px)
        if reason is None:
            H_out, status, model, in_image_shift, rms_px, H_base = Hcand, "ok", name, shift, rms, Hcand
            break
        rejected[name] = reason
        fallback_reason, in_image_shift = reason, shift

    cam_info: dict | None = None
    if camera and H_base is not None:
        cpw = prior_w if cam_prior_w is None else cam_prior_w
        fit = fit_camera(clip_gray.shape, H_base, edge_sets, feet, rail, g0, grid, rail_height, cpw, feet_w,
                         variant=p.cam_variant, cam_fixed_extras=p.cam_fixed_extras)
        if fit is not None:
            Hc, cam_info = fit
            cam_info["H"] = Hc.tolist()
            worst = max(list(cam_info["line_rms_px"].values()) + [cam_info["rail_rms_px"] or 0.0])
            if worst > p.cam_max_rms_px:
                rejected["camera"] = f"camera worst rms {worst:.2f} px > {p.cam_max_rms_px}"
            else:
                anchors_img = to_image(Hc, near_anchors)

                def resid_hy(hv: np.ndarray) -> np.ndarray:
                    Hh = np.append(hv, 1.0).reshape(3, 3)
                    parts = [line_resid_px(Hh, s, p) for s, p in edge_sets.items()]
                    for p_fld, f_img in zip(HIVE_FRONT_FEET, feet):
                        if f_img is not None:
                            parts.append(feet_w * (to_image(Hh, p_fld) - np.asarray(f_img, dtype=np.float64)))
                    if rail is not None:
                        parts.append(rail_scale * _rail_vp_resid_px(Hh, rail))
                    parts.append(p.near_anchor_w * (to_image(Hh, near_anchors) - anchors_img).ravel())
                    return np.concatenate(parts)

                H_hy = np.append(lm(resid_hy, (H_base / H_base[2, 2]).ravel()[:8]), 1.0).reshape(3, 3)
                rms_hy = {s: round(float(np.sqrt(np.mean(line_resid_px(H_hy, s, p) ** 2))), 3) for s, p in edge_sets.items()}
                pts = REFINE_GUARD_POINTS_FLD[REFINE_GUARD_POINTS_FLD[:, 1] >= p.hybrid_agree_min_y_in]
                pb, ph = to_image(H_base, pts), to_image(H_hy, pts)
                vis = (pb[:, 0] >= 0) & (pb[:, 0] < w) & (pb[:, 1] >= lo) & (pb[:, 1] < hi)
                agree = float(np.max(np.linalg.norm(ph[vis] - pb[vis], axis=1))) if np.any(vis) else float("inf")
                cam_info["hybrid_agree_px"] = round(agree, 2)
                reason = None
                if max(rms_hy.values()) > p.refine_max_rms_px:
                    reason = f"hybrid side RMS > {p.refine_max_rms_px} px"
                elif agree > p.hybrid_max_agree_px:
                    reason = f"hybrid moved visible field {agree:.1f} px > {p.hybrid_max_agree_px:.0f}"
                else:
                    reason = check_field_homography(H_hy, clip_gray.shape, rows)
                if reason is None:
                    H_out, model, rms_px = H_hy, "hybrid", rms_hy
                    in_image_shift = guard(H_hy, rms_hy, p.refine_max_rms_px)[1]
                else:
                    rejected["hybrid"] = reason

    if status == "ok":
        fallback_reason = None
    elif not candidates:
        fallback_reason = f"fewer than {p.refine_min_sides} sides found ({n_sides})"
    if cam_info is not None and ("camera" in rejected or "hybrid" in rejected):
        cam_info["rejected"] = rejected.get("camera") or rejected.get("hybrid")
    all_corner_shift = float(np.max(np.linalg.norm(to_image(H_out, corners_fld) - c0, axis=1)))
    feet_count = sum(1 for f in feet if f is not None)

    return {
        "H": H_out.tolist(),
        "refine": status,
        "refine_reason": fallback_reason,
        "line_inliers": line_inliers,
        "line_rms_px": rms_px,
        "feet_found": feet,
        "feet_count": feet_count,
        "in_image_shift_px": round(in_image_shift, 2) if np.isfinite(in_image_shift) else None,
        "corner_shift_px": round(all_corner_shift, 2) if np.isfinite(all_corner_shift) else None,
        "model": model,
        "rejected": rejected,
        "camera": cam_info,
        "rail_pts": 0 if rail is None else int(len(rail)),
        "rail_height_in": rail_height if rail is not None and camera else None,
        "_edges_inliers": edge_inlier_pts,
        "_rail": rail,
        "_edges_rejects": edge_reject_pts,
    }
