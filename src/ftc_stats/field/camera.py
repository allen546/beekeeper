"""Pinhole camera model of the field (floor lines + HIVE feet + near rail) and its Levenberg-Marquardt fit.

Ported unchanged in method from the archive: /Users/allen/Desktop/ftcscout, branch rewrite,
commit 82a12cccfd53089386c2821eab5b8f181e6be511, file src/ftcscout/field.py (L610-782).
Changes: the overlay rows (archive global _ROWS) are the explicit argument `rows`; venue constants come
from FieldParams (data/field/params.json). Everything else is the archive text.
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import FIELD_HALF, HIVE_FRONT_FEET, RAIL_Y, line_resid_px, to_image


# --- Camera model: x ~ K [R | t] X, K = [[f, 0, cx], [0, f, cy], [0, 0, 1]], field inches, Z up ---

def _rodrigues(rv: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(rv, dtype=np.float64).reshape(3, 1))[0]


CAM_FREE = {"pinhole": [], "aspect": [9], "pp": [7, 8], "ppx": [7], "pp_aspect": [7, 8, 9], "fixed": []}
# Broadcast intrinsics (Shanghai CNSHQ1/2, both fields): with principal point and aspect free, 37 qual
# clips outside the v3 check set gave aspect 0.94 (IQR 0.01), principal point offset (+26, +5) px.
# "fixed" uses these and fits only focal length + pose per clip. Re-measure for a new venue.
# NOTE: that aspect was an artefact of the 12.0 in rail height (aspect trades against rail height);
# at the tile-corrected 11.5 in the free fit gives aspect ~0.98-1.0.
# Default "ppx": square pixels, vertical principal point 0, horizontal principal point fitted per clip
# (~+20..+26 px). The vertical one is not pinned by floor lines + rail (it trades against near-field
# depth, ~0.4 in per 40 px); left free it drifted to ~+140 px. The HIVE front legs (a 3D feature off
# the floor) fit best at ~0 and reject +145 (leg RMS 2.2 vs 5.0 px on v3).
# CAM_FIXED_EXTRAS and CAM_VARIANT are data now: data/field/params.json (cam_fixed_extras, cam_variant).


def camera_matrix(cam: np.ndarray, img_shape: tuple[int, int]) -> np.ndarray:
    """3x4 projection from cam = [f, rx, ry, rz, tx, ty, tz, dcx, dcy, log_aspect].

    Principal point at the image centre + (dcx, dcy); fy = f * exp(log_aspect). The base pinhole
    variant keeps the last three at 0 (square pixels, centred).
    """
    h, w = img_shape
    cam = np.asarray(cam, dtype=np.float64)
    ext = cam[7:10] if len(cam) >= 10 else np.zeros(3)
    K = np.array([[cam[0], 0, w / 2.0 + ext[0]], [0, cam[0] * np.exp(ext[2]), h / 2.0 + ext[1]], [0, 0, 1.0]])
    return K @ np.hstack([_rodrigues(cam[1:4]), np.asarray(cam[4:7], dtype=np.float64).reshape(3, 1)])


def camera_to_h(cam: np.ndarray, img_shape: tuple[int, int]) -> np.ndarray:
    """Image->field floor homography implied by the camera."""
    P = camera_matrix(cam, img_shape)
    G = P[:, [0, 1, 3]]
    H = np.linalg.inv(G)
    return H / H[2, 2]


def camera_from_h(H: np.ndarray, img_shape: tuple[int, int]) -> np.ndarray | None:
    """Initial camera from an image->field homography (square pixels, centred principal point)."""
    h, w = img_shape
    G = np.linalg.inv(H)  # field -> image
    T = np.array([[1, 0, -w / 2.0], [0, 1, -h / 2.0], [0, 0, 1.0]])
    G = T @ G
    g1, g2 = G[:, 0], G[:, 1]
    f2 = []
    if abs(g1[2] * g2[2]) > 1e-15:
        f2.append(-(g1[0] * g2[0] + g1[1] * g2[1]) / (g1[2] * g2[2]))
    den = g1[2] ** 2 - g2[2] ** 2
    if abs(den) > 1e-15:
        f2.append(-((g1[0] ** 2 + g1[1] ** 2) - (g2[0] ** 2 + g2[1] ** 2)) / den)
    f2 = [v for v in f2 if v > 0]
    if not f2:
        return None
    f = float(np.sqrt(np.median(f2)))
    M = np.diag([1 / f, 1 / f, 1.0]) @ G
    lam = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    if (lam * M[:, 2])[2] < 0:  # field centre must be in front of the camera
        lam = -lam
    r1, r2, t = lam * M[:, 0], lam * M[:, 1], lam * M[:, 2]
    R = np.column_stack([r1, r2, np.cross(r1, r2)])
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        return None
    rv = cv2.Rodrigues(R)[0].ravel()
    return np.array([f, *rv, *t, 0.0, 0.0, 0.0], dtype=np.float64)


def _project3(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    hom = (P @ np.hstack([X, np.ones((len(X), 1))]).T).T
    return hom[:, :2] / hom[:, 2:3]


def _rail_cam_resid_px(cam: np.ndarray, rail: np.ndarray, img_shape: tuple[int, int], height: float) -> np.ndarray:
    """Rail points' distance to the projected 3D rail line (X, RAIL_Y, height)."""
    a, b = _project3(camera_matrix(cam, img_shape), np.array([[-FIELD_HALF, RAIL_Y, height], [FIELD_HALF, RAIL_Y, height]]))
    n = np.array([b[1] - a[1], a[0] - b[0]])
    n /= np.linalg.norm(n)
    return (rail - a) @ n


def _lm(resid, x0: np.ndarray, iters: int = 60) -> np.ndarray:
    """Small Levenberg-Marquardt with a numeric Jacobian."""
    x = np.asarray(x0, dtype=np.float64).copy()
    r = resid(x)
    lam = 1e-3
    for _ in range(iters):
        J = np.empty((len(r), len(x)))
        for k in range(len(x)):
            dx = 1e-6 * max(1.0, abs(x[k]))
            xp = x.copy()
            xp[k] += dx
            J[:, k] = (resid(xp) - r) / dx
        A = J.T @ J
        try:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -J.T @ r)
        except np.linalg.LinAlgError:
            break
        rn = resid(x + step)
        if rn @ rn < r @ r:
            x, r, lam = x + step, rn, lam * 0.3
            if np.linalg.norm(step) < 1e-10 * (1.0 + np.linalg.norm(x)):
                break
        else:
            lam *= 10.0
            if lam > 1e8:
                break
    return x


def fit_camera(
    img_shape: tuple[int, int],
    H_init: np.ndarray,
    edge_sets: dict[str, np.ndarray],
    feet: list,
    rail: np.ndarray | None,
    g0: np.ndarray,
    grid: np.ndarray,
    rail_height: float,
    prior_w: float = 0.05,
    feet_w: float = 0.15,
    *,
    variant: str,
    cam_init: np.ndarray | None = None,
    cam_fixed_extras: tuple = (),
) -> tuple[np.ndarray, dict] | None:
    """Fit [f, rotation, position] (+ variant extras) to floor-wall lines, HIVE feet and the near rail."""
    base = camera_from_h(H_init, img_shape) if cam_init is None else np.asarray(cam_init, dtype=np.float64).copy()
    if base is None:
        return None
    if variant == "fixed" and cam_init is None:
        base[7:10] = cam_fixed_extras
    free = list(range(7)) + CAM_FREE[variant]
    cam0 = base[free]
    rail_scale = np.sqrt(50.0 / len(rail)) if rail is not None else 0.0

    def full(xv: np.ndarray) -> np.ndarray:
        c = base.copy()
        c[free] = xv
        return c

    def resid(xv: np.ndarray) -> np.ndarray:
        cam = full(xv)
        Hc = camera_to_h(cam, img_shape)
        parts = [line_resid_px(Hc, s, p) for s, p in edge_sets.items()]
        parts.append(prior_w * (to_image(Hc, grid) - g0).ravel())
        for p_fld, f_img in zip(HIVE_FRONT_FEET, feet):
            if f_img is not None:
                parts.append(feet_w * (to_image(Hc, p_fld) - np.asarray(f_img, dtype=np.float64)))
        if rail is not None:
            parts.append(rail_scale * _rail_cam_resid_px(cam, rail, img_shape, rail_height))
        return np.concatenate(parts)

    xv = _lm(resid, cam0)
    cam = full(xv)
    Hc = camera_to_h(cam, img_shape)
    R = _rodrigues(cam[1:4])
    centre = -R.T @ cam[4:7]  # camera position in field inches
    info = {
        "f_px": round(float(cam[0]), 1),
        "position_in": [round(float(v), 1) for v in centre],
        "rail_rms_px": round(float(np.sqrt(np.mean(_rail_cam_resid_px(cam, rail, img_shape, rail_height) ** 2))), 3) if rail is not None else None,
        "line_rms_px": {s: round(float(np.sqrt(np.mean(line_resid_px(Hc, s, p) ** 2))), 3) for s, p in edge_sets.items()},
        "cost": float(np.sum(resid(xv) ** 2)),
        # lines + feet + rail only: comparable across prior weights and rail heights
        "evidence_cost": float(np.sum(resid(xv) ** 2) - np.sum((prior_w * (to_image(Hc, grid) - g0)) ** 2)),
        "variant": variant,
        "params": [round(float(v), 6) for v in cam],
    }
    return Hc, info
