"""Hidden-robot pass (tracker plan step 3, docs/tracker-occlusion-plan.md).

Runs after solve.bridge_and_assemble (+ stabilize). Identities from the solver are kept. For each robot and each
gap in its seen rows (src det or snap), the pass asks: is the robot's last seen box covered by something?

- Container: another robot's seen box, a detection no other robot uses (any tag, e.g. `merged`), or a person box,
  nearer the camera than the robot (box bottom not above the robot's last box bottom by more than DEPTH_TOL_PX).
  Cover is the share of the last seen box inside the union of all such containers; `hidden_behind` names the one
  with the largest single cover (USMITEQ-Q039 32254: two people, 0.43 + 0.12-0.45 each).
  The robot is hidden while one container covers >= COVER_MIN of its last seen box (dropouts <= DROPOUT_S).
- Hidden rows: `src: hidden`, `hidden_behind` (team number, "box" or "person"), `err_in` and `err_method`.
  Position: when the container is an unused box that no other hidden robot shares, the robot is most likely in
  that box (refused `merged` boxes: CNHAQ1-Q033 36911 at 130-135 and 145-160 s): it takes the box's floor point,
  and the hold follows the box (BOX_FOLLOW_IOU). Otherwise linear between its own last and next seen points when
  the implied speed is <= VMAX_FILL_IN_S, but only where that line box is itself covered (else the last seen point:
  USMITEQ-Q045 21363 120-125 s drifted onto open floor beside the referee, Allen 2026-12-06); otherwise, and after
  the last seen point, its last seen point.
- One place at a time: when the container is a box that no other robot uses, and no other hidden robot shares it,
  later seen rows that put the robot more than CONFLICT_IN from its hold, with a box that does not overlap its last
  seen box (IoU < CONFLICT_MAX_IOU), while the hold lasts, are dropped
  (listed in the log with the reason). Case: CNHAQ1-Q033 36911, 147.7-156.5 s (error_cases C3).
- Samples in a gap with no hold: with `floor_of`, the occluder guess (track/occluder.py) may place the robot
  behind a nearer robot or person it could reach; src hidden, err_method occluder.
- A gap without a container keeps the solver's bridge rows (<= solve.MAX_HOLD_S, <= VMAX_FILL_IN_S). Every bridge
  row gets err_in growing with the time to the nearest seen row (FILL_ERR_IN_S): a fill is an estimate, not a sighting.

Pure functions on data. Input rows carry t, x_in, y_in, box, src; det samples carry t and dets (box, fx, fy,
ew, tag, conf); people samples carry t and boxes ([x0, y0, x1, y1, conf]).
"""
from __future__ import annotations

import math

from . import occluder

COVER_MIN = 0.5  # min share of the last seen box inside the container (step 0 data: 0.52-0.98 on 6 cases)
DROPOUT_S = 0.5  # container may be missing this long without ending the hold
GAP_MIN_S = 0.25  # gaps up to this keep the solver's rows
CONFLICT_IN = 24.0  # seen rows farther than this from the hold, while the hold lasts, conflict
CONFLICT_MAX_IOU = 0.1  # ... and its box must not overlap the last seen box (USMITEQ-Q039 31913 144.9 s: pixel-continuous box, floor jump from re-anchoring)
VMAX_FILL_IN_S = 60.0  # above this implied speed, no straight fill (fast moves seen: about 48 in/s, 2026-12-05 note)
BOX_MIN_CONF = 0.15  # unused detections below this are not containers
ROBOT_HALF_IN = 9.0  # 18 in robot
PERSON_ERR_IN = 18.0  # behind a person: no floor size for the container; one robot width (stated constant)
DEPTH_TOL_PX = 8.0  # container box bottom may sit this much above the hidden robot's box bottom
FILL_ERR_IN_S = 28.6  # fill rows: err grows this fast from the nearest seen row; p75 of 0.5 s robot speeds,
#   6 dev clips, 32,661 samples (p50 10.8, p90 43.5); a robot moving unseen (CNHAQ1-Q033 32008 74-76 s,
#   38080 84-85 s, 36911 88-90 s, Allen 2026-12-06) is inside the circle unless it moves faster than this
BOX_FOLLOW_IOU = 0.3  # an unused box this close to the reference box becomes the new reference
SAME_BOX_IOU = 0.7  # two hidden robots in boxes this similar share one box
SEEN = ("det", "snap")


def box_cover(inner: list[float], outer: list[float]) -> float:
    ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return ix * iy / max((inner[2] - inner[0]) * (inner[3] - inner[1]), 1e-9)


def union_cover(inner: list[float], outers: list[list[float]], n: int = 12) -> float:
    """Share of `inner` covered by the union of `outers` (n x n grid of points)."""
    if not outers:
        return 0.0
    x0, y0, x1, y1 = inner
    hit = 0
    for i in range(n):
        for j in range(n):
            px, py = x0 + (i + 0.5) * (x1 - x0) / n, y0 + (j + 0.5) * (y1 - y0) / n
            hit += any(o[0] <= px <= o[2] and o[1] <= py <= o[3] for o in outers)
    return hit / (n * n)


def box_iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def _containers(t: float, team: str, seen_at: dict, dets_at: dict, people_at: dict) -> list[dict]:
    """Candidate containers at time t for `team`: other robots' seen boxes, unused detections, people."""
    out = []
    others = [(tm, r) for tm, r in seen_at.get(t, {}).items() if tm != team]
    for tm, r in others:
        out.append({"kind": "robot", "behind": tm, "box": r["box"], "ew": r.get("_ew")})
    for d in dets_at.get(t, []):
        if d["conf"] < BOX_MIN_CONF or any(box_iou(d["box"], r["box"]) >= 0.5 for _, r in others):
            continue
        out.append({"kind": "box", "behind": "box", "box": d["box"], "ew": d.get("ew"), "tag": d.get("tag"),
                    "fx": d.get("fx"), "fy": d.get("fy")})
    for b in people_at.get(t, []):
        out.append({"kind": "person", "behind": "person", "box": b[:4], "ew": None})
    return out


def _err(c: dict) -> tuple[float, str]:
    if c["kind"] == "person" or not c.get("ew"):
        return PERSON_ERR_IN, "person_default" if c["kind"] == "person" else "robot_default"
    width_in = 18.0 * (c["box"][2] - c["box"][0]) / c["ew"]
    return round(max(ROBOT_HALF_IN, 0.5 * width_in), 1), "container_halfwidth"


def hold_from(a: dict, team: str, times: list[float], seen_at: dict, dets_at: dict, people_at: dict) -> list[tuple[float, dict]]:
    """Times after seen row `a` at which `team` stays hidden, with the container at each time."""
    out: list[tuple[float, dict]] = []
    last_t, last_c = a["t"], None
    ref = a["box"]  # follows an unused box that holds the robot (BOX_FOLLOW_IOU), else stays the last seen box
    for t in times:
        if t <= a["t"]:
            continue
        cs = _containers(t, team, seen_at, dets_at, people_at)
        cs = [c for c in cs if c["box"][3] >= ref[3] - DEPTH_TOL_PX]  # container must be nearer the camera
        best = max(cs, key=lambda c: box_cover(ref, c["box"]), default=None)
        if best is not None and union_cover(ref, [c["box"] for c in cs]) >= COVER_MIN:
            out.append((t, best))
            last_t, last_c = t, best
            if best["kind"] == "box" and box_iou(best["box"], ref) >= BOX_FOLLOW_IOU:
                ref = best["box"]
        elif last_c is not None and t - last_t <= DROPOUT_S:
            out.append((t, last_c))
        else:
            break
    while out and out[-1][0] > last_t:  # do not end a hold on a dropout
        out.pop()
    return out


def apply_hidden(tracks: dict[str, list[dict]], det_samples: list[dict], people_samples: list[dict] | None = None,
                 floor_of=None) -> tuple[dict[str, list[dict]], list[dict]]:
    """Return (tracks with hidden rows, log). See the module doc for the rules.

    floor_of(box) -> {"fx", "fy", "ew", ...} (detect.classify_box with the match's field registration) turns on the
    occluder guess (track/occluder.py) for gap samples without a hold. Without it, those samples stay fills."""
    times = sorted(round(float(s["t"]), 4) for s in det_samples)
    dets_at = {round(float(s["t"]), 4): s["dets"] for s in det_samples}
    people_at = {round(float(s["t"]), 4): s["boxes"] for s in (people_samples or [])}
    seen_at: dict[float, dict[str, dict]] = {}
    for tm, rows in tracks.items():
        for r in rows:
            if r.get("src") in SEEN:
                t = round(float(r["t"]), 4)
                rr = dict(r)
                rr["_ew"] = next((d.get("ew") for d in dets_at.get(t, []) if box_iou(d["box"], r["box"]) >= 0.7), None)
                seen_at.setdefault(t, {})[tm] = rr
    t_end = times[-1] if times else 0.0
    log: list[dict] = []
    out: dict[str, list[dict]] = {}

    # Pass 1: holds per team, from every seen row that starts a gap.
    plans: dict[str, list[dict]] = {}
    for tm, rows in tracks.items():
        seen = [r for r in rows if r.get("src") in SEEN]
        dropped: set[float] = set()
        gaps = []
        i = 0
        while i < len(seen):
            a = seen[i]
            j = i + 1
            while j < len(seen) and round(seen[j]["t"], 4) in dropped:
                j += 1
            nxt = seen[j] if j < len(seen) else None
            if (nxt["t"] if nxt else t_end) - a["t"] <= GAP_MIN_S:
                i = j
                continue
            hold = hold_from(a, tm, times, seen_at, dets_at, people_at)
            # one place at a time: drop far seen rows while an unshared box hold lasts
            k = j
            while k < len(seen):
                s = seen[k]
                st = round(s["t"], 4)
                c = next((c for t, c in hold if t == st), None)
                hx, hy = (c["fx"], c["fy"]) if c is not None and c.get("fx") is not None else (a["x_in"], a["y_in"])
                if (c is None or c["kind"] != "box" or box_iou(s["box"], c["box"]) >= CONFLICT_MAX_IOU
                        or box_iou(s["box"], a["box"]) >= CONFLICT_MAX_IOU
                        or math.hypot(s["x_in"] - hx, s["y_in"] - hy) <= CONFLICT_IN):
                    break
                shared = any(
                    o != tm and o not in seen_at.get(st, {})
                    and (lb := _last_seen_box(tracks[o], st)) is not None and box_cover(lb, c["box"]) >= COVER_MIN
                    for o in tracks
                )
                if shared:
                    break
                dropped.add(st)
                log.append({"team": tm, "t": st, "action": "drop_seen", "row": {kk: s[kk] for kk in ("x_in", "y_in", "box", "conf", "src")},
                            "reason": f"robot held in an unused box at ({hx}, {hy}) since {a['t']} s; this row is {math.hypot(s['x_in'] - hx, s['y_in'] - hy):.0f} in away"})
                k += 1
            nxt = seen[k] if k < len(seen) else None
            b_t = nxt["t"] if nxt else t_end + 1.0
            gaps.append({"a": a, "b": nxt, "hold": [(t, c) for t, c in hold if t < b_t]})
            i = k
        plans[tm] = gaps
        out[tm] = [r for r in rows if not (r.get("src") in SEEN and round(r["t"], 4) in dropped)]

    # Pass 2: write hidden rows. A robot alone in an unused box takes that box's floor point.
    box_holders: dict[float, list[tuple[str, list[float]]]] = {}
    for tm, gaps in plans.items():
        for g in gaps:
            for t, c in g["hold"]:
                if c["kind"] == "box":
                    box_holders.setdefault(t, []).append((tm, c["box"]))
    for tm, gaps in plans.items():
        by_t = {round(r["t"], 4): r for r in out[tm]}
        for g in gaps:
            a, b, hold = g["a"], g["b"], g["hold"]
            span_end = b["t"] if b else t_end + 1.0
            # remove the solver's fill rows inside the gap; they are rewritten below
            for t in [t for t in by_t if a["t"] < t < span_end and by_t[t].get("src") not in SEEN]:
                del by_t[t]
            fill_ok = b is not None and math.hypot(b["x_in"] - a["x_in"], b["y_in"] - a["y_in"]) <= VMAX_FILL_IN_S * max(b["t"] - a["t"], 1e-6)
            hold_t = {t: c for t, c in hold}
            n_occ = 0
            prev_occ = None
            for t in times:
                if not (a["t"] < t < span_end):
                    continue
                if fill_ok:
                    u = (t - a["t"]) / (b["t"] - a["t"])
                    x, y = a["x_in"] * (1 - u) + b["x_in"] * u, a["y_in"] * (1 - u) + b["y_in"] * u
                    bx = [a["box"][q] * (1 - u) + b["box"][q] * u for q in range(4)]
                else:
                    x, y, bx = a["x_in"], a["y_in"], a["box"]
                if t in hold_t:
                    c = hold_t[t]
                    err, how = _err(c)
                    alone = c["kind"] == "box" and c.get("fx") is not None and not any(
                        o != tm and box_iou(ob, c["box"]) >= SAME_BOX_IOU for o, ob in box_holders.get(t, []))
                    if alone:
                        x, y, bx, how = c["fx"], c["fy"], c["box"], how + "+own_box"
                    elif fill_ok:
                        # a hidden robot's box must itself be hidden: off-cover line points fall back to the last seen point
                        cs = [k["box"] for k in _containers(t, tm, seen_at, dets_at, people_at) if k["box"][3] >= bx[3] - DEPTH_TOL_PX]
                        if union_cover(bx, cs) < COVER_MIN:
                            x, y, bx, how = a["x_in"], a["y_in"], a["box"], how + "+held"
                    by_t[t] = {"t": t, "team": tm, "alliance": a["alliance"], "x_in": round(x, 2), "y_in": round(y, 2),
                               "box": [round(v, 1) for v in bx], "conf": 0.0, "src": "hidden",
                               "hidden_behind": c["behind"], "err_in": err, "err_method": how}
                elif floor_of is not None and (og := occluder.guess(
                        a, b, t,
                        [{"behind": o, "box": r["box"], "x_in": r["x_in"], "y_in": r["y_in"]} for o, r in seen_at.get(t, {}).items() if o != tm]
                        + [{"behind": "person", "box": pb[:4]} for pb in people_at.get(t, [])],
                        floor_of, box_cover, COVER_MIN, prev_occ)) is not None:
                    by_t[t] = {"t": t, "team": tm, "alliance": a["alliance"], "x_in": og["x_in"], "y_in": og["y_in"],
                               "box": og["box"], "conf": 0.0, "src": "hidden", "hidden_behind": og["behind"],
                               "err_in": og["err_in"], "err_method": "occluder"}
                    n_occ += 1
                    prev_occ = og["behind"]
                elif fill_ok and b["t"] - a["t"] <= 8.0:
                    by_t[t] = {"t": t, "team": tm, "alliance": a["alliance"], "x_in": round(x, 2), "y_in": round(y, 2),
                               "box": [round(v, 1) for v in bx], "conf": 0.0, "src": "bridge"}
            if n_occ:
                log.append({"team": tm, "action": "occluder", "t0": a["t"], "t1": span_end, "rows": n_occ})
            if hold:
                log.append({"team": tm, "action": "hidden", "t0": hold[0][0], "t1": hold[-1][0],
                            "behind": sorted({c["behind"] for _, c in hold}), "filled": "line" if fill_ok else "hold_last_seen"})
        out[tm] = add_fill_errors([by_t[t] for t in sorted(by_t)])
    return out, log


def add_fill_errors(rows: list[dict]) -> list[dict]:
    """Give every bridge row err_in = ROBOT_HALF_IN + FILL_ERR_IN_S * (time to the nearest seen row)."""
    seen_t = [r["t"] for r in rows if r.get("src") in SEEN]
    j = 0
    for r in rows:
        while j < len(seen_t) and seen_t[j] < r["t"]:
            j += 1
        if r.get("src") != "bridge":
            continue
        cands = [abs(r["t"] - seen_t[k]) for k in (j - 1, j) if 0 <= k < len(seen_t)]
        r["err_in"] = round(ROBOT_HALF_IN + FILL_ERR_IN_S * min(cands, default=0.0), 1)
        r["err_method"] = "fill_time"
    return rows


def _last_seen_box(rows: list[dict], t: float) -> list[float] | None:
    """Box of the last seen row of a robot before t, if the robot is not seen at t."""
    last = None
    for r in rows:
        if r["t"] >= t:
            break
        if r.get("src") in SEEN:
            last = r
    return None if last is None else last["box"]
