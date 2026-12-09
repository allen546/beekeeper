"""Fit of hand-marked floor points: H alone, or H and the lens bend k together (lens.py), least squares in native px.

k is used only when the clicks show it clearly: |k| > K_MIN and more than K_SIGMA standard errors, with at least
MIN_POINTS_K points and an error that falls. Otherwise k = 0 and the fit is the plain homography.
"""
from __future__ import annotations

import cv2
import numpy as np

from .camera import _lm
from .geometry import to_field, to_image
from .lens import K_RANGE, PLAIN, Lens, lens_of, to_native, to_straight

# Wall points: a click on a side wall's foot whose place along the wall is unknown ({"img", "wall", "label"}). One residual
# each: the native-px distance to the drawn wall foot (the place along it is free). WALLS: (field axis held, its value).
WALLS = {"wall_left": (0, -72.0), "wall_right": (0, 72.0), "wall_far": (1, 72.0), "wall_near": (1, -72.0)}
MIN_POINTS_K = 8  # 16 numbers for 9 unknowns; the sigma and error tests below still decide (10 until 2026-12-03)
K_MIN, K_SIGMA = 0.03, 3.0  # the 5 straight references fit |k| 0.003-0.017, sd 0.009-0.020 (2026-12-02-s0b-refs.md)
F_SCALE = 72.0


def _arrays(points):
    return (np.array([p["img"] for p in points], dtype=np.float64), np.array([p["field"] for p in points], dtype=np.float64))


def errors_px(H, points, lens: Lens = PLAIN) -> np.ndarray:
    """Native-pixel distance between each marked point and its field point under H and the lens."""
    img, fld = _arrays(points)
    e = np.linalg.norm(to_native(to_image(np.asarray(H, dtype=np.float64), fld), lens) - img, axis=1)
    return np.where(np.isfinite(e), e, 1e4)


def wall_errors_px(H, walls, lens: Lens = PLAIN) -> np.ndarray:
    """Signed native-px distance of each wall click from the drawn foot of its wall, perpendicular to the curve."""
    if not walls:
        return np.zeros(0)
    H = np.asarray(H, dtype=np.float64)
    img = np.array([w["img"] for w in walls], dtype=np.float64)
    ax = np.array([WALLS[w["wall"]][0] for w in walls])
    f = to_field(H, to_straight(img, lens))
    f[np.arange(len(f)), ax] = [WALLS[w["wall"]][1] for w in walls]
    t = np.zeros_like(f)
    t[np.arange(len(f)), 1 - ax] = 0.5
    with np.errstate(all="ignore"):
        for _ in range(8):  # nearest point of the curve: slide along the wall until the offset is perpendicular
            q = to_native(to_image(H, np.concatenate([f - t, f, f + t])), lens).reshape(3, -1, 2)
            tan, d = q[2] - q[0], img - q[1]
            n2 = (tan ** 2).sum(axis=1)
            out = (tan[:, 0] * d[:, 1] - tan[:, 1] * d[:, 0]) / np.sqrt(n2)
            step = np.clip((d * tan).sum(axis=1) / n2, -20, 20)
            if not np.nanmax(np.abs(step), initial=0.0) > 1e-6:
                break
            f = f + t * 2 * np.nan_to_num(step)[:, None]
    return np.where(np.isfinite(out), out, 1e4)


def _result(points, H, lens, k_sd, walls=()) -> dict:
    img, fld = _arrays(points)
    e_px = errors_px(H, points, lens)
    e_in = np.linalg.norm(to_field(H, to_straight(img, lens)) - fld, axis=1)
    extra = {"wall_errors_px": [round(float(e), 2) for e in wall_errors_px(H, walls, lens)]} if walls else {}
    return {**extra, "H": H.tolist(), "lens_k": round(float(lens.k), 4), "aspect": lens.aspect, "centre_y": lens.cy, "lens_k_sd": None if k_sd is None else round(float(k_sd), 4),
            "inliers": len(points), "total_points": len(points),
            "median_error_in": float(np.median(e_in)), "max_error_in": float(np.max(e_in)),
            "median_error_px": float(np.median(e_px)), "max_error_px": float(np.max(e_px)),
            "point_errors_in": [round(float(e), 3) for e in e_in], "point_errors_px": [round(float(e), 2) for e in e_px]}


def _sse(r) -> float:
    return sum(e * e for e in r["point_errors_px"]) + sum(e * e for e in r.get("wall_errors_px", []))


def worst_px(r) -> float:
    return max([r["max_error_px"]] + [abs(e) for e in r.get("wall_errors_px", [])])


def fit_h(points, lens: Lens = PLAIN, walls=()) -> dict:
    """H for a given lens (straight px -> field): the homography of the straightened clicks; with wall points, refined in native px."""
    img, fld = _arrays(points)
    if len(points) < 4:
        raise ValueError(f"need at least 4 points, got {len(points)}")
    G, _ = cv2.findHomography(fld, to_straight(img, lens), 0)
    if G is None or abs(np.linalg.det(G)) < 1e-12:
        raise ValueError("no homography for these points")
    if walls:
        return _refine(points, walls, G, lens, bend=False)
    H = np.linalg.inv(G)
    return _result(points, H / H[2, 2], lens, None)


def _refine(points, walls, G, base: Lens, bend: bool) -> dict:
    """Levenberg-Marquardt from field->straight G over H (and k when `bend`), point and wall errors in native px, equal weight per residual."""
    img, fld = _arrays(points)
    G = G @ np.diag([F_SCALE, F_SCALE, 1.0])
    G = G / G[2, 2]
    fn = np.c_[fld / F_SCALE, np.ones(len(fld))]
    S = np.diag([1 / F_SCALE, 1 / F_SCALE, 1.0])
    x0, scale = G.ravel()[:8], np.maximum(np.abs(G.ravel()[:8]), 1e-3)
    if bend:
        x0, scale = np.append(x0, base.k), np.append(scale, 0.1)
    n = len(x0)

    def resid(x):
        v = x * scale
        lens = base._replace(k=float(v[8])) if bend else base
        if not K_RANGE[0] < lens.k < K_RANGE[1]:
            return np.full(img.size + len(walls), 1e4)
        M = np.append(v[:8], 1.0).reshape(3, 3)
        q = fn @ M.T
        r = (to_native(q[:, :2] / q[:, 2:], lens) - img).ravel()
        if walls:
            r = np.append(r, wall_errors_px(np.linalg.inv(M @ S), walls, lens))
        return np.nan_to_num(r, nan=1e4)

    x = _lm(resid, x0 / scale)
    r = resid(x)
    sd = None
    if bend:
        J = np.stack([(resid(x + d) - r) / 1e-6 for d in np.eye(n) * 1e-6], axis=1)
        cov = np.linalg.pinv(J.T @ J) * float(r @ r) / max(1, len(r) - n)
        sd = np.sqrt(max(cov[8, 8], 0.0)) * scale[8]
    v = x * scale
    H = np.linalg.inv(np.append(v[:8], 1.0).reshape(3, 3) @ S)
    return _result(points, H / H[2, 2], base._replace(k=float(v[8])) if bend else base, sd, walls)


def fit_h_k(points, base: Lens = PLAIN, walls=()) -> dict:
    """H and k together, errors in native px. Starts from the best k of a coarse grid, then Levenberg-Marquardt."""
    grid = np.arange(-0.4, 0.201, 0.1)
    start = min((fit_h(points, base._replace(k=float(k))) for k in grid), key=_sse)  # the walls enter in the refinement
    return _refine(points, walls, np.linalg.inv(np.array(start["H"])), base._replace(k=start["lens_k"]), bend=True)


def fit_auto(points, base: Lens = PLAIN, walls=()) -> dict:
    """fit_h_k when the bend is clear, else fit_h with k = 0."""
    plain = fit_h(points, base._replace(k=0.0), walls)
    if len(points) < MIN_POINTS_K:
        return plain
    bent = fit_h_k(points, base, walls)
    clear = abs(bent["lens_k"]) > max(K_MIN, K_SIGMA * bent["lens_k_sd"]) and _sse(bent) < 0.7 * _sse(plain)
    return bent if clear else plain


def _split(marks):
    return [m for m in marks if "wall" not in m], [m for m in marks if "wall" in m]


def _rank2(points) -> bool:
    f = _arrays(points)[1]
    return np.linalg.matrix_rank(f - f.mean(axis=0), tol=1e-6) == 2


def _drop(marks, limit_px, fit, floor) -> tuple[list[dict], dict]:
    """Drop floor points and wall points one at a time while the worst error is over the limit (never under `floor` floor points)."""
    keep = list(marks)
    r = fit(*_split(keep))
    while worst_px(r) > limit_px:
        trials = []
        for j in range(len(keep)):
            pts, walls = _split(keep[:j] + keep[j + 1:])
            if len(pts) >= floor and _rank2(pts):
                trials.append((fit(pts, walls), keep[:j] + keep[j + 1:]))
        if not trials:
            break
        r, keep = min(trials, key=lambda t: _sse(t[0]))
    return keep, r


def blame(points, limit_px: float, base: Lens = PLAIN, walls=()) -> tuple[list[str], dict]:
    """Marks that disagree with the rest, worst first, and the fit without them (for display: a person moves them).

    Drops one mark at a time, the one whose removal leaves the smallest squared error, with and without a lens bend.
    The bent explanation wins when it needs fewer drops, or as many and its squared error per degree of freedom is under half.
    """
    best, walls = None, list(walls)
    for bent in (False, True):
        if bent and len(points) <= MIN_POINTS_K:
            continue
        keep, r = _drop(list(points) + walls, limit_px, (lambda q, w: fit_h_k(q, base, w)) if bent else (lambda q, w: fit_h(q, base._replace(k=0.0), w)), MIN_POINTS_K if bent else 6)
        kp, kw = _split(keep)
        cost = _sse(r) / (2 * len(kp) + len(kw) - (9 if bent else 8))
        done = worst_px(r) <= limit_px
        if best is None or (done, len(keep)) > best[:2] or ((done, len(keep)) == best[:2] and cost < 0.5 * best[2]):
            best = (done, len(keep), cost, r)
    r = best[3]
    marks = list(points) + walls
    e = np.append(errors_px(r["H"], points, lens_of(r)), np.abs(wall_errors_px(r["H"], walls, lens_of(r))))
    return [marks[j]["label"] for j in np.argsort(-e) if e[j] > limit_px], r
