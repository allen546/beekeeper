"""Per-clip admission gates (Allen 2026-11-30: the error rate must be 0, so every clip is checked).

A clip enters the store only if every gate passes; otherwise its record gets status `manual` with the
reasons. Gates here work on the cut clip itself (not the raw file it came from):

  clock_trace : on every frame of [start, start + 158], the clock reads the value the start predicts
                (display V means remaining time in (V-1, V]; measured 2026-11-30):
                  e in [0, 30)    robot   V = 150 - floor(e)
                  e in [30, 38)   hand    V = 38 - floor(e)
                  e in [38, 158)  gamepad V = 158 - floor(e)
                  e >= 158        0
                Near a tick (within TICK_TOL_S) either neighbour value is accepted; the first second
                may show 2:30 or 2:29 (off-grid first tick seen at CNSHQ1). A value up to MAX_LAG_S late
                (stream stall, resumed late) is accepted and recorded in late_intervals; any other
                value (ahead of time, or later) fails at once.
                Unreadable frames (value None) are no evidence: allowed only in short runs.
  bar         : the match bar is shown at the clip's clock box on sampled frames.
  continuity  : frames cover the whole window, no PTS gap > MAX_GAP_S, no decoder errors.
  field       : not black > MAX_BLACK_S, not frozen > MAX_FROZEN_S (shorter freezes recorded in
                frozen_runs), no cut-away >= MAX_CUT_S.
Catches: wrong start, frozen video, dropped or repeated stream segments, replays and cut-aways.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

MATCH_S = 158.0
# Tolerances follow the need (Allen 2026-11-30): scouting statistics, not frame-exact timing.
# Gross errors (wrong match, missing seconds, frozen/black/cut-away field) must fail; sub-second
# jitter must not reject good matches.
TICK_TOL_S = 0.25
# Stream stalls (measured USMISCM3, 2026-11-30, work/colab/diag_freeze2.out): the whole frame stops and
# the stream resumes 0.3-1 s late without jumping back, so the clock reads up to ~1 s behind for a while.
# A late read up to MAX_LAG_S is accepted and recorded; a clock ahead of time, or later than that, fails.
MAX_LAG_S = 1.0
# At the match start some overlays cross-fade from the team-intro screen to the match bar (CNSHQ1-Q003,
# CNHAQ1-Q001, 2026-11-30: bar fully shown 1.3-1.7 s after the start). In the first START_GRACE_S an
# unreadable clock or a missing bar is no evidence; a readable wrong value still fails.
START_GRACE_S = 2.5
MAX_NONE_RUN_S = 1.0
MAX_NONE_FRAC = 0.05
MAX_GAP_S = 0.5
READ_EVERY = 3  # clock read on every 3rd frame (10 fps at 30 fps)
BAR_EVERY = 15  # bar check on every 15th frame (2 fps at 30 fps)
MAX_NO_BAR_S = 1.0


def expected(e: float) -> tuple[str | None, int] | None:
    """(icon, value) the clock shows e seconds after the match start; None before the start."""
    if e < 0:
        return None
    if e < 30:
        return "robot", 150 - math.floor(e)
    if e < 38:
        return "hand", 38 - math.floor(e)
    if e < MATCH_S:
        return "gamepad", 158 - math.floor(e)
    return None, 0


def allowed(e: float) -> set[tuple[str | None, int]]:
    out = set()
    for d in (-TICK_TOL_S, 0.0, TICK_TOL_S):
        x = expected(e + d)
        if x is not None:
            out.add(x)
    if 0 <= e < 1.0 + TICK_TOL_S:
        out |= {("robot", 150), ("robot", 149), ("none", 150), (None, 150)}
    return out


PRE_START = {("none", 150), (None, 150), ("none", 0), (None, 0)}


def late_ok(e: float) -> set[tuple[str | None, int]]:
    """Values the clock may show if the stream runs up to MAX_LAG_S behind (never ahead)."""
    out = set()
    for d in np.arange(0.0, MAX_LAG_S + TICK_TOL_S + 1e-9, 0.05):
        x = expected(e - d)
        if x is not None:
            out.add(x)
        else:  # the display may still show the pre-match state (USMISCM3-Q012: 0:00 at e=0.003)
            out |= PRE_START
    return out


def classify(e: float, icon: str | None, val: int | None) -> str:
    """One clock read at match time e: 'ok' (the value the start predicts), 'late' (up to MAX_LAG_S
    behind: a stream stall), 'wrong' (anything else) or 'none' (unreadable: no evidence).
    An unreadable icon (None) is no evidence; a readable wrong icon is an error."""
    if val is None:
        return "none"

    def match(vals):
        return any(val == v and (ic is None or icon is None or icon == ic) for ic, v in vals)
    if match(allowed(e)):
        return "ok"
    if match(late_ok(e)):
        return "late"
    return "wrong"


def _intervals(es: list[float], gap: float) -> list[list[float]]:
    """Group sorted times into [first, last] runs; a new run starts after a gap > `gap`."""
    out: list[list[float]] = []
    for e in es:
        if out and e - out[-1][1] <= gap:
            out[-1][1] = e
        else:
            out.append([e, e])
    return [[round(a, 2), round(b, 2)] for a, b in out]


@dataclass
class GateResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)  # hard errors: the clip is rejected
    stats: dict = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)  # non-fatal findings: the clip is admitted as 'flagged'



def check_trace(pts: np.ndarray, reads: list[tuple[str | None, int | None]], start: float, fps: float,
                bar: list[bool] | None = None, decode_errors: list[str] | None = None) -> GateResult:
    """pts: frame times (clip PTS); reads: (icon, value) per frame; bar: bar shown per sampled frame
    (every BAR_EVERY-th frame of the window)."""
    reasons: list[str] = []
    pts = np.asarray(pts, float)
    win = (pts >= start) & (pts < start + MATCH_S)
    idx = np.nonzero(win)[0]
    stats = {"frames": int(len(idx))}
    if len(idx) == 0:
        return GateResult(False, ["no_frames_in_window"], stats)
    # continuity
    if pts[idx[0]] > start + MAX_GAP_S or pts[idx[-1]] < start + MATCH_S - MAX_GAP_S:
        reasons.append(f"window_not_covered:{pts[idx[0]] - start:.3f}..{pts[idx[-1]] - start:.3f}")
    gaps = np.diff(pts[idx])
    if len(gaps) and gaps.max() > MAX_GAP_S:
        k = int(np.argmax(gaps))
        reasons.append(f"pts_gap:{gaps.max():.3f}s_at_e={pts[idx[k]] - start:.2f}")
    stats["max_gap_s"] = float(gaps.max()) if len(gaps) else None
    if decode_errors:
        reasons.append(f"decode_errors:{len(decode_errors)}")
    # clock values
    wrong, late, none_run, none_max, none_n = [], [], 0, 0, 0
    n_read = 0
    for i in idx:
        if reads[i] is None:  # frame not sampled for reading
            continue
        n_read += 1
        e = pts[i] - start
        icon, val = reads[i]
        if val is None and e < START_GRACE_S:
            continue
        if val is None:
            none_run += 1
            none_n += 1
            none_max = max(none_max, none_run)
            continue
        none_run = 0
        kind = classify(e, icon, val)
        if kind == "late":
            late.append(round(float(e), 3))
        elif kind == "wrong":
            wrong.append((round(float(e), 3), icon, val))
    stats.update(wrong=len(wrong), read=n_read, unreadable=none_n, late_reads=len(late),
                 late_intervals=_intervals(late, 1.0))
    if wrong:
        reasons.append(f"wrong_clock:{len(wrong)}_first={wrong[0]}")
    step = len(idx) / max(n_read, 1)  # frames per read
    if none_max * step / fps > MAX_NONE_RUN_S:
        reasons.append(f"unreadable_run:{none_max * step / fps:.2f}s")
    if none_n > MAX_NONE_FRAC * max(n_read, 1):
        reasons.append(f"unreadable_frac:{none_n / max(n_read, 1):.3f}")
    # bar
    if bar is not None:
        run, worst = 0, 0
        for b in bar[math.ceil(START_GRACE_S * fps / BAR_EVERY):]:  # bar samples start at the match start
            run = 0 if b else run + 1
            worst = max(worst, run)
        stats["bar_missing_max_run"] = worst
        if worst * BAR_EVERY / fps > MAX_NO_BAR_S:
            reasons.append(f"bar_missing_run:{worst}")
    return GateResult(not reasons, reasons, stats)


TRACE_CHUNK_S = 40.0

# field-content gate (thresholds from 2026-11-30 measurements: real CNHAQ1-Q003 field crop has
# brightness >= 87.7, frame-to-frame mean abs diff 1st percentile 0.41, edge correlation to the match
# median >= 0.44; verifier attack clips: blacked field brightness 1.8, frozen field diff 0.00)
BLACK_LUM = 15.0
FROZEN_DIFF = 0.1
CUT_CORR = 0.2
MAX_BLACK_S = 1.0
# A field-only freeze (venue camera feed stalls in their broadcast software; the overlay clock keeps
# exact time; the picture then jumps forward) lasted 0.6-1.3 s on USMISCM3 (2026-11-30). Timing stays
# right and about 1 s of motion is missing: accepted up to MAX_FROZEN_S and recorded.
MAX_FROZEN_S = 2.0
FROZEN_RECORD_S = 0.5
MAX_CUT_S = 2.0
FIELD_SAMPLE_EVERY = 15  # 2 fps at 30 fps


def _edges(a: np.ndarray) -> np.ndarray:
    return np.abs(np.diff(a, axis=1))[:-1] + np.abs(np.diff(a, axis=0))[:, :-1]


def _zs(a: np.ndarray) -> np.ndarray:
    sd = a.std()
    return (a - a.mean()) / sd if sd > 0 else a * 0


def check_field(pts: np.ndarray, lum: np.ndarray, diff: np.ndarray, samples: list[np.ndarray],
                sample_pts: list[float], start: float, fps: float) -> GateResult:
    """Field area (overlay rows excluded) over the match window: not black, not frozen, no cut-away."""
    pts = np.asarray(pts, float)
    win = (pts >= start) & (pts < start + MATCH_S)
    reasons = []

    def longest(mask: np.ndarray) -> float:
        run = worst = 0
        for m in mask:
            run = run + 1 if m else 0
            worst = max(worst, run)
        return worst / fps

    black_s = longest(np.asarray(lum)[win] < BLACK_LUM)
    frozen_s = longest(np.nan_to_num(np.asarray(diff)[win], nan=99.0) < FROZEN_DIFF)
    dup_frac = float(np.mean(np.nan_to_num(np.asarray(diff)[win], nan=99.0) < 0.5)) if win.any() else None
    ws = [k for k, p in enumerate(sample_pts) if start <= p < start + MATCH_S]
    corr = []
    if len(ws) >= 4:
        S = np.stack([samples[k] for k in ws]).astype(np.float32)
        me = _zs(_edges(np.median(S, 0)))
        corr = [float((_zs(_edges(x)) * me).mean()) for x in S]
    cut_s = 0.0
    run = 0
    for c in corr:
        run = run + 1 if c < CUT_CORR else 0
        cut_s = max(cut_s, run * FIELD_SAMPLE_EVERY / fps)
    fz = np.nan_to_num(np.asarray(diff)[win], nan=99.0) < FROZEN_DIFF
    pw = pts[win]
    frozen_runs, k = [], 0
    while k < len(fz):
        if fz[k]:
            j = k
            while j < len(fz) and fz[j]:
                j += 1
            if (j - k) / fps >= FROZEN_RECORD_S:
                frozen_runs.append([round(float(pw[k] - start), 2), round((j - k) / fps, 2)])
            k = j
        else:
            k += 1
    if black_s > MAX_BLACK_S:
        reasons.append(f"field_black:{black_s:.1f}s")
    if frozen_s > MAX_FROZEN_S:
        reasons.append(f"field_frozen:{frozen_s:.1f}s")
    if cut_s >= MAX_CUT_S:
        reasons.append(f"field_cutaway:{cut_s:.1f}s")
    if not corr:
        reasons.append("field_too_few_samples")
    stats = {"black_s": black_s, "frozen_s": frozen_s, "frozen_runs": frozen_runs, "cut_s": cut_s,
             "edge_corr_min": min(corr) if corr else None, "dup_frame_frac": dup_frac,
             "lum_median": float(np.median(np.asarray(lum)[win])) if win.any() else None}
    return GateResult(not reasons, reasons, stats)


def field_rows(b, fh: int) -> tuple[int, int]:
    """Rows of the scaled whole frame that show the field: everything on the far side of the bar."""
    if b.y + b.h / 2 < 360:
        return int(np.ceil((b.y + b.h) * fh / 720)), fh
    return 0, int(b.y * fh / 720)


def trace_clip(rel: str, box: tuple[int, int, int, int], start: float, fps: float, reader) -> dict:
    """Full-trace audit (not an admission gate since 2026-11-30: ~4 min per clip on the Pi; the gate is
    checkpoints.checkpoint_clip). Kept to audit flagged against clean clips later. Decode the clip strip around the clock box over [start - 0.5, start + MATCH_S + 0.5] and gate it.
    `rel` is relative to FTC_RAW_ROOT (the caller points it at the staging clips folder)."""
    from . import locate, video
    from .scan import gray

    b = locate.Box(*box)
    st, x_in = locate.strip(b)
    fw, fh = st.w, (st.w * 9 // 16) // 2 * 2
    r0, r1 = field_rows(b, fh)
    pts_all, reads, bar, errors = [], [], [], []
    lum, diff, samples, sample_pts, prev = [], [], [], [], None
    t0, t1 = max(start - 0.5, 0.0), start + MATCH_S + 0.5
    t = t0
    while t < t1:
        n = min(TRACE_CHUNK_S, t1 - t)
        frames, pts = video.decode(rel, ss=t, t=n, crop=st.crop(), errors=errors, with_field=(fw, fh))
        for f, p in zip(frames, pts):
            k = len(pts_all)
            strip_f = f[:st.h]
            if k % READ_EVERY == 0:
                r = reader.read_box(gray(strip_f[:, x_in:x_in + b.w]))
                reads.append((r.icon, r.value_s))
            else:
                reads.append(None)
            pts_all.append(float(p))
            if start <= p < start + MATCH_S and k % BAR_EVERY == 0:
                bar.append(locate.bar_at(strip_f, b, x_in))
            fld = gray(f[st.h:][r0:r1]).astype(np.float32)
            lum.append(float(fld.mean()))
            diff.append(float(np.abs(fld - prev).mean()) if prev is not None else np.nan)
            prev = fld
            if k % FIELD_SAMPLE_EVERY == 0:
                samples.append(fld)
                sample_pts.append(float(p))
        t += n
    pts_arr = np.array(pts_all)
    g = check_trace(pts_arr, reads, start, fps, bar=bar, decode_errors=errors)
    fg = check_field(pts_arr, np.array(lum), np.array(diff), samples, sample_pts, start, fps)
    auto_end = first_transition(pts_arr, reads, "robot", "hand")
    return {"passed": g.passed, "reasons": g.reasons, "stats": g.stats, "auto_end_s": auto_end,
            "decode_errors": errors[:5], "field": {"passed": fg.passed, "reasons": fg.reasons, "stats": fg.stats}}


def first_transition(pts: np.ndarray, reads: list, old_icon: str, new_icon: str, hold: int = 3) -> float | None:
    """PTS of the first read showing new_icon for `hold` reads right after a read showing old_icon
    (resolution: READ_EVERY frames, ~0.1 s; enough for scouting)."""
    keep = [k for k, r in enumerate(reads) if r is not None]
    pts = np.asarray(pts)[keep]
    reads = [reads[k] for k in keep]
    last_old = None
    for k, (icon, _) in enumerate(reads):
        if icon == old_icon:
            last_old = k
        elif icon == new_icon and last_old is not None:
            if all(reads[j][0] == new_icon for j in range(k, min(k + hold, len(reads)))):
                return float(pts[k])
    return None


ID_OFFSETS_S = (1.5, 3.5, 5.5, 7.5)  # after AUTO end, inside the 8 s transition
# Cut clips are mp4: an input -ss lands on the keyframe before the target, so the 10 s .ts margin
# (video.SEEK_MARGIN) is not needed. video.decode still raises if a window start is not reached.
CLIP_SEEK_MARGIN_S = 1.0


def identity_clip(rel: str, box: tuple[int, int, int, int], auto_end: float, reader) -> list[dict]:
    """Team numbers and scores read from the full-width bar at ID_OFFSETS_S after AUTO end."""
    from . import locate, overlay_id, video

    b = locate.Box(*box)
    # one decode over the transition, then the first frame at or after each offset
    t0 = auto_end + ID_OFFSETS_S[0]
    fr, pp = video.decode(rel, ss=t0, t=ID_OFFSETS_S[-1] - ID_OFFSETS_S[0] + 0.2, crop=(1280, b.h, 0, b.y),
                          seek_margin=CLIP_SEEK_MARGIN_S)
    ks = sorted({int(np.searchsorted(pp, auto_end + d)) for d in ID_OFFSETS_S} - {len(pp)})
    frames, pts = fr[ks], pp[ks]
    bb = locate.Box(b.w, b.h, b.x, 0)
    return [{"t": float(p), **overlay_id.read_bar(f, bb, reader)} for f, p in zip(frames, pts)]


def alliance_agreement(read: list[str] | None, want: list[str]) -> str:
    """'exact' if the two numbers are FTCScout's (order-free); 'fragment' if each is FTCScout's
    number or a proper contiguous piece of it (a digit missed beside a logo: '6424' for 16424);
    'unreadable' if None; else 'conflict'. A fragment is no evidence either way."""
    if read is None:
        return "unreadable"
    if sorted(read) == want:
        return "exact"
    for w0, w1 in (want, want[::-1]):
        if all(r == w or (len(r) < len(w) and r in w) for r, w in zip(read, (w0, w1))):
            return "fragment"
    return "conflict"


def check_identity(reads: list[dict], red: tuple, blue: tuple, auto: tuple[int, int] | None) -> GateResult:
    """Fails only if a read shows a different number on either alliance (wrong match, field or
    event). Unreadable alliances and fragments of the expected numbers are no evidence. With no
    read that shows exactly FTCScout's teams on both alliances (order-free), the gate passes with
    flag `team_reads_none`: identity then rests on id_time alone (Allen 2026-11-30). AUTO score is
    recorded, not gated (the live score can be corrected during the transition: CNHAQ1 Q3 blue
    showed 53 then 48)."""
    want_r, want_b = sorted(map(str, red)), sorted(map(str, blue))
    ok_reads, fragments, reasons, flags = 0, 0, [], []
    for r in reads:
        kinds = (alliance_agreement(r["red_teams"], want_r), alliance_agreement(r["blue_teams"], want_b))
        if "conflict" in kinds:
            reasons.append(f"teams_differ_at_{r['t']:.2f}:{r['red_teams']}|{r['blue_teams']}")
        elif kinds == ("exact", "exact"):
            ok_reads += 1
        elif "fragment" in kinds:
            fragments += 1
    if ok_reads == 0:
        flags.append("team_reads_none")
    last = reads[-1] if reads else {}
    stats = {"team_reads_ok": ok_reads, "team_reads_fragment": fragments, "reads": len(reads),
             "auto_score_overlay": [last.get("red_score"), last.get("blue_score")],
             "auto_score_ftcscout": list(auto) if auto else None}
    stats["auto_score_agrees"] = auto is not None and stats["auto_score_overlay"] == list(auto)
    return GateResult(not reasons, reasons, stats, flags)


ALIGN_SIZE = (320, 180)
ALIGN_MAX_DIFF = 1.0  # mean abs grey difference; a lossless copy decodes to identical pixels (~0)
ALIGN_SEARCH_S = 15.0  # look this far before the requested cut start (> largest keyframe gap)


def align_clip(clip_rel: str, clip_root: str, raw_rel: str, raw_root: str, requested_cs: float,
               video_start: float) -> dict:
    """Raw time of the clip's first video frame: the raw keyframe whose decoded pixels equal it.
    (ffmpeg -ss with -c copy can start one keyframe before the requested one on mp4 sources.)"""
    from . import video

    cf, _ = video.decode(clip_rel, root=clip_root, ss=video_start, t=0.1, size=ALIGN_SIZE, gray=True)
    if len(cf) == 0:
        return {"passed": False, "reasons": ["clip_has_no_first_frame"]}
    rf, rp = video.decode(raw_rel, root=raw_root, ss=max(requested_cs - ALIGN_SEARCH_S, 0.0),
                          t=ALIGN_SEARCH_S + 0.5, keyframes_only=True, size=ALIGN_SIZE, gray=True)
    d = [float(np.abs(cf[0].astype(np.int16) - f.astype(np.int16)).mean()) for f in rf]
    if not d:
        return {"passed": False, "reasons": ["no_raw_keyframes_near_cut"]}
    k = int(np.argmin(d))
    second = sorted(d)[1] if len(d) > 1 else None
    ok = d[k] <= ALIGN_MAX_DIFF
    return {"passed": ok, "reasons": [] if ok else [f"first_frame_matches_no_raw_keyframe:min_diff={d[k]:.2f}"],
            "actual_cut_start_raw_s": float(rp[k]) if ok else None, "requested_cut_start_raw_s": requested_cs,
            "diff": d[k], "second_diff": second}
