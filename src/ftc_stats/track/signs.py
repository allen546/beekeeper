"""Stage 3b: Closed-set ROBOT SIGN anchoring via RapidOCR PP-OCRv4 CTC forward pass + LED hue.

Ported cleanly from archive scratch/robotgt/plate_anchor.py (CTC reader, 2026-11-25) with:
- RapidOCR only (no macOS Vision subprocess, cross-platform Mac/Linux/Colab)
- time-based (seconds) kinematics and spacing instead of hardcoded 25 fps frame counts (audit C2)
- single calibrated `team_ll` output (no duplicate `team_ll + alliance_ll` double-counting, audit C6)
- streaming `clip_reader.iter_frames` (no cv2 seek drift, works at any source resolution/fps)
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from ftc_stats.clip_reader import iter_frames

CTC_LINE_MIN = -4.0     # line must explain best team within 4 nats of its own greedy reading
CTC_FRAME_CAP = 8.0     # one frame adds at most 8 nats between two teams
CTC_ACCEPT = 3.0        # tracklet accepted when best team leads by >= 3 nats (~20:1)
CTC_EARLY_STOP = 8.0
CTC_COLOUR_PRIOR = 2.0  # nats penalty against opposite alliance when LED colour is clear
CTC_COLOUR_DIFF = 0.15
MAX_TEAM_LL = 12.0

_RAPID_OCR = None


def _get_rapid_ocr():
    global _RAPID_OCR
    if _RAPID_OCR is None:
        from rapidocr_onnxruntime import RapidOCR
        _RAPID_OCR = RapidOCR()
    return _RAPID_OCR


def sign_patch_alliance_scores(bgr: np.ndarray, norm_box: list[float] | None = None) -> tuple[float, float]:
    """Measure Red vs Blue LED background pixel fraction on the sign patch around digits."""
    h, w = bgr.shape[:2]
    if norm_box is not None:
        bx1, by1, bx2, by2 = norm_box
        bw, bh = max(bx2 - bx1, 0.05), max(by2 - by1, 0.05)
        x1 = max(0, int((bx1 - 0.18 * bw) * w))
        y1 = max(0, int((by1 - 0.35 * bh) * h))
        x2 = min(w, int((bx2 + 0.18 * bw) * w))
        y2 = min(h, int((by2 + 0.35 * bh) * h))
        patch = bgr[y1:y2, x1:x2]
    else:
        patch = bgr
    if patch.size == 0:
        return 0.0, 0.0
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    non_white = (S >= 55) & (V >= 45)
    red_px = ((H <= 16) | (H >= 162)) & non_white
    blue_px = (H >= 90) & (H <= 135) & non_white
    denom = max(float(patch.shape[0] * patch.shape[1]), 1.0)
    return float(red_px.sum() / denom), float(blue_px.sum() / denom)


def ctc_logp(logp: np.ndarray, label: list[int]) -> float:
    """Exact CTC forward-algorithm log-probability of `label` under per-timestep `logp` (T, C)."""
    ext = [0]
    for c in label:
        ext += [c, 0]
    S, T = len(ext), logp.shape[0]
    a = np.full(S, -np.inf)
    a[0] = logp[0, 0]
    if S > 1:
        a[1] = logp[0, ext[1]]
    skip_ok = np.array([s >= 2 and ext[s] != 0 and ext[s] != ext[s - 2] for s in range(S)])
    for t in range(1, T):
        prev = a
        a = prev.copy()
        a[1:] = np.logaddexp(a[1:], prev[:-1])
        sk = np.full(S, -np.inf)
        sk[2:] = np.where(skip_ok[2:], prev[:-2], -np.inf)
        a = np.logaddexp(a, sk) + logp[t, ext]
    return float(np.logaddexp(a[S - 1], a[S - 2]))


def _quad_crop(img: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32)
    w = max(4, int(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3]))))
    h = max(4, int(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2]))))
    M = cv2.getPerspectiveTransform(pts, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _plain_sign_rois(bgr: np.ndarray) -> list[tuple[np.ndarray, list[float]]]:
    """Deskewed Red/Blue LED sign patches extracted directly by colour connected components."""
    ih, iw = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    red_m = (((H <= 16) | (H >= 162)) & (S >= 55) & (V >= 45)).astype(np.uint8) * 255
    blue_m = ((H >= 90) & (H <= 135) & (S >= 55) & (V >= 45)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))
    out = []
    for col, mask in (("red", red_m), ("blue", blue_m)):
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(closed)
        for idx in range(1, n):
            x, y, bw, bh, area = stats[idx]
            if bw < 10 or bh < 5 or area < 60:
                continue
            pts = np.column_stack(np.where(lab == idx))[:, ::-1].astype(np.float32)
            (cx, cy), (rw, rh), ang = cv2.minAreaRect(pts)
            if rw < rh:
                rw, rh = rh, rw
                ang += 90.0
            if rw < 14 or rh < 4 or rw / max(rh, 1.0) < 1.15:
                continue
            scale = min(max(3.0, 54.0 / max(rh, 1.0)), 6.0)
            ow, oh = max(24, int(round(rw * 1.25 * scale))), max(24, int(round(rh * 1.45 * scale)))
            M = cv2.getRotationMatrix2D((cx, cy), ang, scale)
            M[0, 2] += ow / 2.0 - cx
            M[1, 2] += oh / 2.0 - cy
            patch = cv2.warpAffine(bgr, M, (ow, oh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            rf, bf = sign_patch_alliance_scores(patch, [0.15, 0.2, 0.85, 0.8])
            if (col == "red" and rf < 0.08) or (col == "blue" and bf < 0.08):
                continue
            out.append((patch, [x / iw, y / ih, (x + bw) / iw, (y + bh) / ih]))
    return out


def _orientations(line: np.ndarray) -> list[np.ndarray]:
    if line.shape[0] > line.shape[1]:
        return [np.ascontiguousarray(np.rot90(line, 1)), np.ascontiguousarray(np.rot90(line, -1))]
    return [line, np.ascontiguousarray(np.rot90(line, 2))]


def ctc_crop_evidence(
    crop: np.ndarray,
    all_teams: list[str],
    team_alliance: dict[str, str],
    ocr=None,
) -> dict[str, float] | None:
    """Score one robot crop -> {team: relative log-likelihood <= 0}, or None if unreadable."""
    ocr = ocr or _get_rapid_ocr()
    rec = ocr.text_rec
    chars = rec.postprocess_op.character
    cidx = {c: i for i, c in enumerate(chars)}
    cand = {t: [cidx[c] for c in t] for t in all_teams}
    ih, iw = crop.shape[:2]
    det = ocr.text_det(crop)[0]
    det_lines = []
    for pts in (det if det is not None else []):
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        det_lines.append((_quad_crop(crop, pts), [min(xs) / iw, min(ys) / ih, max(xs) / iw, max(ys) / ih]))
    n_digits = min(len(t) for t in all_teams)
    best = None
    _, Hh, Ww = rec.rec_image_shape

    def _score_lines(lines: list[tuple[np.ndarray, list[float]]]) -> None:
        nonlocal best
        for line, nb in lines:
            rf, bf = sign_patch_alliance_scores(line)
            colour = "red" if rf - bf > CTC_COLOUR_DIFF else ("blue" if bf - rf > CTC_COLOUR_DIFF else None)
            at_edge = nb[0] <= 0.025 or nb[2] >= 0.975
            for img in _orientations(line):
                ratio = max(Ww / Hh, img.shape[1] / max(img.shape[0], 1))
                norm = rec.resize_norm_img(img, ratio)[np.newaxis].astype(np.float32)
                lp = np.log(np.clip(rec.session(norm)[0][0], 1e-12, 1.0))
                if at_edge:
                    gi = lp.argmax(1)
                    txt = "".join(chars[i] for k, i in enumerate(gi) if i != 0 and (k == 0 or i != gi[k - 1]))
                    if sum(ch.isdigit() for ch in txt) < n_digits:
                        continue
                g = float(lp.max(1).sum())
                ll = {t: ctc_logp(lp, idx) - g for t, idx in cand.items()}
                if colour:
                    ll = {t: v - (CTC_COLOUR_PRIOR if team_alliance[t] != colour else 0.0) for t, v in ll.items()}
                top = max(ll.values())
                if top >= CTC_LINE_MIN and (best is None or top > best[0]):
                    best = (top, ll)

    _score_lines(det_lines)
    # Only run slower colour-component deskewing when RapidOCR text_det did not already yield a clean read.
    if best is None or best[0] < -1.5:
        _score_lines(_plain_sign_rois(crop))
    if best is None:
        return None
    top, ll = best
    return {t: max(-CTC_FRAME_CAP, v - top) for t, v in ll.items()}


def _tracklet_speeds(obs: list[dict]) -> dict[float, float]:
    """Floor speed (in/s) at each observation timestamp `t`."""
    if len(obs) <= 1:
        return {o["t"]: 20.0 for o in obs}
    spds: dict[float, float] = {}
    for k, o in enumerate(obs):
        o0, o1 = obs[max(0, k - 2)], obs[min(len(obs) - 1, k + 2)]
        dt = max(o1["t"] - o0["t"], 1e-3)
        spds[o["t"]] = math.hypot(o1["fx"] - o0["fx"], o1["fy"] - o0["fy"]) / dt
    return spds


def preselect_times(obs: list[dict], *, max_cands: int = 10, min_dt_s: float = 0.25) -> list[float]:
    """Select well-spaced low-speed, high-conf candidate timestamps before video decoding."""
    spds = _tracklet_speeds(obs)
    scored = []
    for o in obs:
        x1, y1, x2, y2 = o["box"]
        if x2 - x1 < 16 or y2 - y1 < 16:
            continue
        area = (x2 - x1) * (y2 - y1)
        clipped = y2 >= 714.0
        q = 0.45 * math.log1p(area) - 0.035 * min(spds[o["t"]], 80.0) + 1.5 * o["conf"] - (1.5 if clipped else 0.0)
        scored.append((q, o["t"]))
    scored.sort(reverse=True)
    chosen: list[float] = []
    for _, t in scored:
        if all(abs(t - ct) >= min_dt_s for ct in chosen):
            chosen.append(t)
            if len(chosen) >= max_cands:
                break
    return chosen


def aggregate_reads(reads: list[dict[str, float]], all_teams: list[str]) -> dict[str, float] | None:
    """Combine per-frame relative log-likelihoods into one calibrated `team_ll` (no double-counting)."""
    if not reads:
        return None
    agg = {t: sum(r[t] for r in reads) for t in all_teams}
    if len(all_teams) == 1:
        return {all_teams[0]: MAX_TEAM_LL}
    ranked = sorted(all_teams, key=lambda t: agg[t], reverse=True)
    best_t = ranked[0]
    margin = agg[best_t] - agg[ranked[1]]
    if margin < CTC_ACCEPT:
        return None
    bonus = min(MAX_TEAM_LL, margin)
    return {t: round(bonus if t == best_t else max(-MAX_TEAM_LL, agg[t] - agg[best_t]), 3) for t in all_teams}


def anchor_tracklets(
    clip_path: str | Path,
    match_start_s: float,
    tracklets: list[dict],
    match_teams: dict[str, list[str]],
    *,
    max_frames_per_tracklet: int = 3,
    min_obs: int = 15,
    always_ids: set[int] | None = None,
    decode_fps: float = 12.5,
    ocr=None,
) -> dict[int, dict]:
    """Anchor tracklets to known match team numbers via single-pass clip decode + closed-set CTC OCR.

    tracklets: list of {"id": int, "obs": [{"t": float, "box": [x1,y1,x2,y2], "fx": float, "fy": float, "conf": float}]}
    Returns {tid: {"team_ll": {team: float}, "reads": list[dict]}}.
    """
    team_alliance = {str(tm): al for al, tms in match_teams.items() for tm in tms}
    all_teams = list(team_alliance)
    out = {int(tr["id"]): {"team_ll": {t: 0.0 for t in all_teams}, "reads": []} for tr in tracklets}
    if not tracklets or not all_teams:
        return out

    # 1. Pre-select candidate timestamps per tracklet (skip tiny shards unless explicitly requested e.g. seeds)
    must_keep = always_ids or set()
    tr_cands: dict[int, tuple[dict[float, dict], list[float], dict[float, float]]] = {}
    needed_ts: list[float] = []
    for tr in tracklets:
        tid = int(tr["id"])
        obs = sorted(tr["obs"], key=lambda o: o["t"])
        if len(obs) < (2 if tid in must_keep else min_obs):
            continue
        cands = preselect_times(obs, max_cands=max(6, max_frames_per_tracklet * 2))
        if cands:
            by_t = {o["t"]: o for o in obs}
            tr_cands[tid] = (by_t, cands, _tracklet_speeds(obs))
            needed_ts.extend(cands)
    if not needed_ts:
        return out

    # 2. Single streaming pass over [min_t, max_t] at 1280x720, keeping nearest frame to each needed timestamp
    needed_sorted = sorted(set(needed_ts))
    frame_imgs: dict[float, np.ndarray] = {}
    ptr = 0
    t_lo, t_hi = max(-1.0, needed_sorted[0] - 0.1), needed_sorted[-1] + 0.1
    for fs in iter_frames(clip_path, match_start_s, t_start=t_lo, t_end=t_hi, fps=decode_fps, size=(1280, 720)):
        while ptr < len(needed_sorted) and needed_sorted[ptr] < fs.match_t_s - 0.08:
            ptr += 1
        k = ptr
        while k < len(needed_sorted) and abs(needed_sorted[k] - fs.match_t_s) <= 0.08:
            frame_imgs.setdefault(needed_sorted[k], fs.bgr)
            k += 1
        if len(frame_imgs) == len(needed_sorted):
            break

    # 3. Sharpness rank + closed-set CTC scoring with early stop
    ocr = ocr or _get_rapid_ocr()
    for tid, (by_t, cands, spds) in tr_cands.items():
        ranked_ts = []
        for t in cands:
            img = frame_imgs.get(t)
            if img is None:
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in by_t[t]["box"]]
            crop = img[max(0, y1):min(720, y2), max(0, x1):min(1280, x2)]
            if crop.shape[0] < 16 or crop.shape[1] < 16:
                continue
            sharp = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            q = math.log1p(sharp) + 0.45 * math.log1p((x2 - x1) * (y2 - y1)) - 0.035 * min(spds[t], 80.0) + 1.5 * by_t[t]["conf"]
            ranked_ts.append((q, t))
        ranked_ts.sort(reverse=True)
        chosen: list[float] = []
        for _, t in ranked_ts:
            if all(abs(t - ct) >= 0.35 for ct in chosen):
                chosen.append(t)
                if len(chosen) >= max_frames_per_tracklet:
                    break

        evs: list[dict[str, float]] = []
        reads_log: list[dict] = []
        for t in chosen:
            x1, y1, x2, y2 = [int(round(v)) for v in by_t[t]["box"]]
            crop = frame_imgs[t][max(0, y1):min(720, y2), max(0, x1):min(1280, x2)]
            ev = ctc_crop_evidence(crop, all_teams, team_alliance, ocr=ocr)
            if ev is None:
                continue
            evs.append(ev)
            reads_log.append({"t": round(t, 3), "team": max(ev, key=ev.get), "rel_ll": {tm: round(v, 2) for tm, v in ev.items()}})
            if len(evs) >= 2 and len(all_teams) >= 2:
                agg = sorted((sum(r[tm] for r in evs) for tm in all_teams), reverse=True)
                if agg[0] - agg[1] >= CTC_EARLY_STOP:
                    break

        team_ll = aggregate_reads(evs, all_teams)
        if team_ll is not None:
            out[tid] = {"team_ll": team_ll, "reads": reads_log}
    return out
