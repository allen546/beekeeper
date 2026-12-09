"""Occluder guess for a robot that vanished with nothing over its last box (tracker plan step 3, Allen 2026-12-06).

Cases (CNHAQ1-Q033, Allen's replay review): 32008 went behind 36911 (74-76 s), 38080 behind 37505 (84-85 s),
36911 behind 32008 (88-90 s). The straight fill left a box on empty floor.

At a sample time t in a gap after seen row A (and before seen row B, if any):
- Candidates: other robots' seen boxes and person boxes at t.
- Placement: A's box (same size) moved the least distance that puts it inside the candidate box, so that
  >= COVER_MIN of it is covered. Its floor point comes from `floor_of` (detect.classify_box on the placed box).
- Reach: the floor point is reachable from A, and B is reachable from it, at REACH_IN_S (p90 of 0.5 s robot
  speeds on the 6 dev clips, 43.5 in/s; 2026-12-06), plus one robot half-width.
- Choice: the candidate with the smallest pixel move. If a different occluder needs less than AMBIGUOUS_RATIO
  times that move, the guess is ambiguous and no guess is made (no silent fallback: the fill stays an estimate).
- Continuity: if the occluder of the previous sample is still a candidate, it is kept (no switching jitter).
- Error: the larger of the occluder's half-width in inches and the distance from the placed point to the occluder's
  floor point, plus a robot half-width: the robot can be anywhere in the area the occluder hides.
"""
from __future__ import annotations

import math
from typing import Callable

REACH_IN_S = 43.5
AMBIGUOUS_RATIO = 1.5
ROBOT_HALF_IN = 9.0


def place_inside(box: list[float], outer: list[float]) -> list[float]:
    """Move `box` (keeping its size) the least distance to lie inside `outer`; centre it where it does not fit."""
    w, h = box[2] - box[0], box[3] - box[1]
    out = []
    for lo, size, olo, ohi in ((box[0], w, outer[0], outer[2]), (box[1], h, outer[1], outer[3])):
        if size >= ohi - olo:
            lo = 0.5 * (olo + ohi) - 0.5 * size
        else:
            lo = min(max(lo, olo), ohi - size)
        out.append(lo)
    return [out[0], out[1], out[0] + w, out[1] + h]


def guess(
    a: dict,
    b: dict | None,
    t: float,
    occluders: list[dict],
    floor_of: Callable[[list[float]], dict],
    cover: Callable[[list[float], list[float]], float],
    cover_min: float,
    prev_behind: str | None = None,
) -> dict | None:
    """Return {"behind", "x_in", "y_in", "box", "err_in"} or None. `occluders`: [{"behind", "box", "x_in"?, "y_in"?}]."""
    cands = []
    for o in occluders:
        if o["box"][3] < a["box"][3] - 8.0:  # occluder must not be farther than the robot was
            continue
        pb = place_inside(a["box"], o["box"])
        if cover(pb, o["box"]) < cover_min:
            continue
        f = floor_of(pb)
        x, y = f["fx"], f["fy"]
        if math.hypot(x - a["x_in"], y - a["y_in"]) > REACH_IN_S * (t - a["t"]) + ROBOT_HALF_IN:
            continue
        if b is not None and math.hypot(b["x_in"] - x, b["y_in"] - y) > REACH_IN_S * (b["t"] - t) + ROBOT_HALF_IN:
            continue
        move = math.hypot(pb[0] - a["box"][0], pb[1] - a["box"][1])
        ofl = (o["x_in"], o["y_in"]) if o.get("x_in") is not None else (lambda g: (g["fx"], g["fy"]))(floor_of(o["box"]))
        ow = floor_of(o["box"])
        half_in = 0.5 * 18.0 * (o["box"][2] - o["box"][0]) / max(ow["ew"], 1.0)
        err = max(half_in, math.hypot(x - ofl[0], y - ofl[1])) + ROBOT_HALF_IN
        cands.append((move, o["behind"], {"behind": o["behind"], "x_in": round(x, 2), "y_in": round(y, 2),
                                          "box": [round(v, 1) for v in pb], "err_in": round(err, 1)}))
    if not cands:
        return None
    cands.sort(key=lambda c: c[0])
    keep = next((c for c in cands if prev_behind is not None and c[1] == prev_behind), None)
    if keep is not None:  # continuity: stay behind the same occluder while it is still possible
        return keep[2]
    best = cands[0]
    rival = next((c for c in cands[1:] if c[1] != best[1]), None)
    if rival is not None and rival[0] < AMBIGUOUS_RATIO * max(best[0], 1.0):
        return None
    return best[2]


def floor_fn(reg: dict) -> Callable[[list[float]], dict]:
    """floor_of for apply_hidden from a field registration (field.json): detect.classify_box, the one box-to-floor map."""
    import numpy as np

    from ftc_stats.field import camera
    from ftc_stats.field.lens import lens_of

    from .detect import classify_box

    H = np.asarray(reg["H"], dtype=np.float64)
    P = camera.camera_matrix(np.asarray(reg["camera"]["params"], dtype=np.float64), (720, 1280))
    lens = lens_of(reg)
    return lambda b: classify_box(b, H, P, lens)
