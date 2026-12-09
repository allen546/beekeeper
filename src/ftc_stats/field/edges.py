"""Image features for the line refinement: wall edges, HIVE feet, near-wall rail.

Ported unchanged in method from the archive: /Users/allen/Desktop/ftcscout, branch rewrite,
commit 82a12cccfd53089386c2821eab5b8f181e6be511, file src/ftcscout/field.py (L417-550, L559-607).
Changes: the overlay rows (archive global _ROWS) are the explicit argument `rows`; venue constants come
from FieldParams (data/field/params.json). Everything else is the archive text.
"""
from __future__ import annotations

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .geometry import HIVE_FRONT_FEET, LINE_SPANS, to_image
from .params import FieldParams, Rows, lohi


def _sample_gray(gray: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Bilinearly sample a float32 grayscale image at (N, 2) pixel coordinates."""
    pts = xy.astype(np.float32).reshape(-1, 1, 2)
    return cv2.remap(gray, pts[:, :, 0], pts[:, :, 1], cv2.INTER_LINEAR, borderValue=np.nan).reshape(-1)


def find_wall_edges(
    gray_blur: np.ndarray,
    H: np.ndarray,
    side: str,
    rows: Rows,
    p: FieldParams,
    radius: float | None = None,
) -> np.ndarray:
    """Search along outward normals of a predicted field edge for the innermost floor->wall edge."""
    radius = p.wall_radius if radius is None else radius
    step, n, tmin, tmax = p.wall_step, p.wall_n, p.wall_tmin, p.wall_tmax
    min_grad, floor_min, min_contrast = p.wall_min_grad, p.wall_floor_min, p.wall_min_contrast
    span_fn, out_dir = LINE_SPANS[side]
    out_vec = np.asarray(out_dir, dtype=np.float64)
    h, w = gray_blur.shape
    lo, hi = lohi(rows, h)
    pts: list[np.ndarray] = []
    s_grid = np.arange(-radius, radius + step, step)
    k = int(round(3.0 / step))

    for t in np.linspace(tmin, tmax, n):
        p_fld = np.asarray(span_fn(float(t)), dtype=np.float64)
        a, b = to_image(H, [p_fld, p_fld + out_vec * 3.0])
        d = b - a
        norm = float(np.linalg.norm(d))
        if norm < 1e-6:
            continue
        d /= norm
        if not (0 <= a[0] < w and lo + 2 <= a[1] < hi - 1):
            continue

        prof_xy = a[None] + s_grid[:, None] * d[None]
        v = _sample_gray(gray_blur, prof_xy)
        if np.isnan(v).any():
            ok = ~np.isnan(v)
            if ok.sum() < len(v) * 0.6:
                continue
            v = np.where(ok, v, float(np.nanmean(v)))

        g = np.gradient(v) / step
        inside = np.concatenate([np.full(k, np.nan), v[:-k]])
        outside = np.r_[sliding_window_view(np.r_[v, np.full(k, np.nan)][1:], k).min(1), np.nan][: len(v)]
        cand = (g < -min_grad) & (inside > floor_min) & (inside - outside > min_contrast)
        cand &= np.r_[False, (g[1:-1] <= g[:-2]) & (g[1:-1] <= g[2:]), False]
        idx = np.flatnonzero(cand)
        if len(idx) == 0:
            continue

        i = int(idx[0])
        if 0 < i < len(g) - 1:
            den = g[i - 1] - 2.0 * g[i] + g[i + 1]
            off = 0.5 * (g[i - 1] - g[i + 1]) / den if den != 0.0 else 0.0
        else:
            off = 0.0
        pts.append(a + (s_grid[i] + off * step) * d)

    return np.array(pts, dtype=np.float64).reshape(-1, 2)


def ransac_line(pts: np.ndarray, thresh: float = 1.5, iters: int = 300, seed: int = 0) -> np.ndarray | None:
    """Fit a 2D line via RANSAC and return a boolean inlier mask, or None if too few points."""
    if len(pts) < 6:
        return None
    rng = np.random.default_rng(seed)
    best: np.ndarray | None = None
    best_count = 0
    for _ in range(iters):
        i, j = rng.choice(len(pts), 2, replace=False)
        p, q = pts[i], pts[j]
        nrm = np.array([q[1] - p[1], p[0] - q[0]], dtype=np.float64)
        norm = float(np.linalg.norm(nrm))
        if norm < 1e-6:
            continue
        nrm /= norm
        inl = np.abs((pts - p) @ nrm) < thresh
        cnt = int(inl.sum())
        if cnt > best_count:
            best = inl
            best_count = cnt
    return best


def find_hive_front_feet(gray_raw: np.ndarray, H: np.ndarray, win: int = 35) -> list[list[float] | None]:
    """Locate the bottom-centre of the dark foot pad at each front HIVE leg."""
    h, w = gray_raw.shape
    out: list[list[float] | None] = []
    for p_fld in HIVE_FRONT_FEET:
        px, py = to_image(H, p_fld)
        x, y = int(round(px)), int(round(py))
        x0, x1 = max(0, x - win), min(w, x + win)
        y0, y1 = max(0, y - win), min(h, y + win)
        if x1 - x0 < 10 or y1 - y0 < 10:
            out.append(None)
            continue

        patch = gray_raw[y0:y1, x0:x1]
        bg = float(np.percentile(patch, 70))
        thresh = min(85.0, max(55.0, bg - 40.0))
        mask = (patch < thresh).astype(np.uint8)
        n_cc, lab, stats, centroids = cv2.connectedComponentsWithStats(mask)

        best: tuple[float, int] | None = None
        for k in range(1, n_cc):
            area = int(stats[k, cv2.CC_STAT_AREA])
            cw = int(stats[k, cv2.CC_STAT_WIDTH])
            ch = int(stats[k, cv2.CC_STAT_HEIGHT])
            if area < 12 or area > 350 or cw > 25 or ch > 28 or ch < 3:
                continue
            # Require the bright silver leg immediately above the dark rubber foot pad.
            lx0 = max(0, int(stats[k, cv2.CC_STAT_LEFT]) - 4)
            lx1 = min(patch.shape[1], int(stats[k, cv2.CC_STAT_LEFT]) + cw + 4)
            ly1 = int(stats[k, cv2.CC_STAT_TOP])
            ly0 = max(0, ly1 - 15)
            if ly1 <= ly0 or float(patch[ly0:ly1, lx0:lx1].max()) < bg + 15.0:
                continue
            d = float(np.hypot(centroids[k][0] + x0 - px, centroids[k][1] + y0 - py))
            if best is None or d < best[0]:
                best = (d, k)

        if best is None:
            out.append(None)
            continue
        ys, xs = np.nonzero(lab == best[1])
        yb = int(ys.max())
        sel = ys >= yb - 1
        out.append([round(float(xs[sel].mean() + x0), 2), round(float(yb + 0.5 + y0), 2)])
    return out


def find_near_rail(gray_blur: np.ndarray, rows: Rows, p: FieldParams) -> np.ndarray | None:
    """Image points on the top edge of the near-wall rail, or None.

    The rail is the long dark bar across the bottom of the view; floor shows above it and, through
    the clear wall, below it. Per column, take the strongest bright->dark steps going down that
    start a dark bar with brighter floor again within ~22 px below (this rejects the bottom edge of
    the view), then RANSAC a near-horizontal line that spans at least half the image.
    """
    h, w = gray_blur.shape
    y0, x0, x1, step = p.rail_search_y0, p.rail_search_x0, p.rail_search_x1, p.rail_search_step
    y1 = lohi(rows, h)[1] - 4
    cand = []
    for x in range(max(x0, 1), min(x1, w - 1), step):
        col = gray_blur[y0:y1, x - 1:x + 2].mean(1)
        g = np.gradient(col)
        for i in np.argsort(g)[:4]:
            if not (3 <= i < len(col) - 28 and g[i] < -6 and col[i - 3] > 70):
                continue
            bar = col[i + 2:i + 6].mean()
            if bar > col[i - 3] - 35:
                continue
            # a bar, not the bottom of the view: floor shows again below it, through the clear wall
            if col[i + 6:i + 28].max() > bar + 25:
                cand.append((x, y0 + i))
    pts = np.array(cand, dtype=np.float64)
    if len(pts) < 20:
        return None
    rng = np.random.default_rng(0)
    best, best_n = None, 0
    for _ in range(600):
        a, b = pts[rng.choice(len(pts), 2, replace=False)]
        if abs(b[0] - a[0]) < 200 or abs((b[1] - a[1]) / (b[0] - a[0])) > 0.1:
            continue
        nrm = np.array([b[1] - a[1], a[0] - b[0]])
        nrm /= np.linalg.norm(nrm)
        inl = np.abs((pts - a) @ nrm) < 1.5
        if int(inl.sum()) > best_n:
            best, best_n = inl, int(inl.sum())
    if best is None or best_n < p.rail_min_pts:
        return None
    p = pts[best]
    return p if np.ptp(p[:, 0]) > 0.45 * w else None


def _rail_vp_resid_px(H: np.ndarray, rail: np.ndarray) -> np.ndarray:
    """Rail points' distance to the line through their centroid and the X vanishing point of H."""
    vp = np.linalg.inv(H) @ np.array([1.0, 0.0, 0.0])
    c = np.array([*rail.mean(0), 1.0])
    line = np.cross(c, vp)
    return (rail @ line[:2] + line[2]) / np.hypot(line[0], line[1])
