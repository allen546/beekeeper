"""Stage 3c: Pure kinematic tracklets + N-robot global HiGHS MILP solver + capped gap bridge.

Ported cleanly from archive scratch/robotgt/tracklet_solver.py with audit fixes:
- C1: Infers `alliance_left` ('red'|'blue') from sign evidence (never assumes Red on left)
- C2: All windows/velocities/gaps in seconds `t`, never hardcoded 25 fps frame indices
- B4: Gap bridging capped at MAX_HOLD_S = 8.0 s
- C5: Fixes backward-loop early-break bug in edge construction; pure functions, no globals
- C6: Uses single calibrated `team_ll` from signs.py (no alliance_ll double-counting)
- Practice mode: supports N = 1..4 robots (solo lab drills through full 4-robot matches)
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .eval import box_iou

MIN_CONF = 0.20
ISO_DIST_IN = 24.0
ISO_IOU = 0.05
PARKED_MIN_DIST_IN = 14.0
PARKED_MAX_IOU = 0.02
PARKED_MAX_STEP_IN = 1.8
CONTACT_MIN_IOU = 0.50
CONTACT_MAX_RUNNER_IOU = 0.15
CHAIN_MAX_DT_S = 0.25
CHAIN_MAX_SPEED_IN_S = 95.0
VMAX_IN_S = 115.0
MAX_EDGE_DT_S = 12.0
FALLBACK_EDGE_DT_S = 35.0
MAX_HOLD_S = 8.0
SNAP_MAX_PATH_IN = 10.0
SNAP_MIN_OTHER_IN = 18.0
SEED_STAGES = ((0.35, 18.0, 0.15, 12.0), (0.20, 12.0, 0.30, 20.0))


def _box_cover(inner: list[float], outer: list[float]) -> float:
    ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = max((inner[2] - inner[0]) * (inner[3] - inner[1]), 1e-9)
    return (ix * iy) / area


def _dist(a: dict, b: dict) -> float:
    return math.hypot(a["fx"] - b["fx"], a["fy"] - b["fy"])


def clean_dets(dets: list[dict], *, use_size: bool = True) -> list[dict]:
    """Filter low-conf/out/small boxes and deduplicate overlapping ok and merged boxes."""
    kept = [
        dict(d) for d in dets
        if d["conf"] >= MIN_CONF and (not use_size or d.get("tag", "ok") not in ("small", "out"))
    ]
    ok_boxes = [d for d in kept if not use_size or d.get("tag", "ok") == "ok"]
    merged_boxes = [d for d in kept if use_size and d.get("tag") == "merged"]

    dedup_ok: list[dict] = []
    for d in sorted(ok_boxes, key=lambda x: -x["conf"]):
        if any(
            (box_iou(d["box"], o["box"]) >= 0.45 and _dist(d, o) < 18.0)
            or (box_iou(d["box"], o["box"]) >= 0.20 and _dist(d, o) < 13.0)
            for o in dedup_ok
        ):
            continue
        dedup_ok.append(d)

    dedup_merged: list[dict] = []
    for m in sorted(merged_boxes, key=lambda x: -x["conf"]):
        if sum(_box_cover(o["box"], m["box"]) >= 0.45 for o in dedup_ok) >= 2:
            continue
        if any(
            box_iou(m["box"], o["box"]) >= 0.50
            or (box_iou(m["box"], o["box"]) >= 0.20 and _dist(m, o) < 14.0)
            for o in dedup_ok
        ):
            continue
        if any(box_iou(m["box"], o["box"]) >= 0.45 for o in dedup_merged):
            continue
        dedup_merged.append(m)
    return dedup_ok + dedup_merged


def seed_starts(samples: list[dict], n_robots: int, *, t_start: float = 0.0) -> tuple[float, list[dict]]:
    """Find `n_robots` well-separated `ok` detections near `t_start`, sorted left-to-right by `fx`."""
    for min_conf, min_gap, max_iou, win_s in SEED_STAGES:
        best_t: float | None = None
        best_score = -1e9
        best_chosen: list[dict] = []
        for s in samples:
            t = float(s["t"])
            if not (t_start - 1.0 <= t <= t_start + win_s):
                continue
            ok = [d for d in s["dets"] if d["conf"] >= min_conf and d.get("tag", "ok") == "ok"]
            if len(ok) < n_robots:
                continue
            chosen: list[dict] = []
            for d in sorted(ok, key=lambda x: -x["conf"]):
                if all(_dist(d, c) >= min_gap and box_iou(d["box"], c["box"]) < max_iou for c in chosen):
                    chosen.append(d)
                    if len(chosen) == n_robots:
                        break
            if len(chosen) < n_robots:
                continue
            bal = 12.0 if (n_robots == 4 and sum(c["fx"] < 0.0 for c in chosen) == 2) else 0.0
            sc = bal + sum(c["conf"] for c in chosen) - 0.35 * abs(t - t_start)
            if sc > best_score:
                best_score, best_t, best_chosen = sc, t, chosen
        if best_t is not None:
            return best_t, sorted(best_chosen, key=lambda d: (d["fx"], d["fy"]))
    raise RuntimeError(f"Could not find {n_robots} well-separated robots near t={t_start:.1f}s")


def _endpoint_vel(obs: list[dict], at_start: bool) -> tuple[float, float]:
    if len(obs) < 2:
        return 0.0, 0.0
    sub = obs[: min(4, len(obs))] if at_start else obs[-min(4, len(obs)) :]
    dt = sub[-1]["t"] - sub[0]["t"]
    if dt <= 1e-3:
        return 0.0, 0.0
    return (sub[-1]["fx"] - sub[0]["fx"]) / dt, (sub[-1]["fy"] - sub[0]["fy"]) / dt


def build_tracklets(samples: list[dict], seed_t: float, seed_dets: list[dict]) -> tuple[list[dict], list[int]]:
    """Build pure kinematic tracklets: isolated + parked-stationary + unambiguous close-contact chains.

    1. Isolated `ok` detections chain by mutual nearest-neighbor kinematics.
    2. Stationary side-by-side robots (e.g. match start, AUTO->TELEOP transition) chain in parked mode
       when non-overlapping (IoU < 0.02, dist >= 14 in) and moving < 1.8 in/step.
    3. Remaining non-merged close-contact `ok` detections chain only when frame-to-frame IoU is
       unambiguous (top >= 0.50, runner-up < 0.15 both ways), preserving collisions without swaps.
    """
    n_s = len(samples)
    ok_by_s = [[d for d in s["dets"] if d.get("tag", "ok") == "ok"] for s in samples]
    merged_by_s = [[d for d in s["dets"] if d.get("tag") == "merged"] for s in samples]
    ts = [float(s["t"]) for s in samples]

    # Classify each ok detection as isolated, parked-stationary, or seed.
    iso_sets: list[set[int]] = []
    parked_sets: list[set[int]] = []
    seed_keys: dict[int, tuple[int, int]] = {}

    for si, s in enumerate(samples):
        t = ts[si]
        ds = s["dets"]
        ok = ok_by_s[si]
        has_next = si + 1 < n_s and 0.0 < (ts[si + 1] - t) <= 0.16
        has_prev = si > 0 and 0.0 < (t - ts[si - 1]) <= 0.16
        ok_next = ok_by_s[si + 1] if has_next else []
        ok_prev = ok_by_s[si - 1] if has_prev else []
        iso_i: set[int] = set()
        park_i: set[int] = set()

        for di, d in enumerate(ok):
            if abs(t - seed_t) < 1e-4:
                for k, sd in enumerate(seed_dets):
                    if d is sd:
                        seed_keys[k] = (si, di)
            near = [o for o in ds if o is not d and (_dist(d, o) < ISO_DIST_IN or box_iou(d["box"], o["box"]) >= ISO_IOU)]
            if not near:
                iso_i.add(di)
            elif (has_next or has_prev) and all(
                o.get("tag", "ok") == "ok"
                and _dist(d, o) >= PARKED_MIN_DIST_IN
                and box_iou(d["box"], o["box"]) < PARKED_MAX_IOU
                for o in near
            ):
                ref_ok = ok_next if has_next else ok_prev
                if any(_dist(d, d2) < PARKED_MAX_STEP_IN for d2 in ref_ok) and all(
                    any(_dist(o, o2) < PARKED_MAX_STEP_IN for o2 in ref_ok) for o in near
                ):
                    park_i.add(di)
        iso_sets.append(iso_i)
        parked_sets.append(park_i)

    # Pass 1: link isolated + parked detections via mutual nearest neighbor across short gaps.
    chainable = [iso_sets[si] | parked_sets[si] for si in range(n_s)]
    open_tail = {(si, di) for si in range(n_s) for di in chainable[si]}
    open_head = {(si, di) for si in range(n_s) for di in chainable[si]}
    nxt_link: dict[tuple[int, int], tuple[int, int]] = {}
    prv_link: dict[tuple[int, int], tuple[int, int]] = {}

    for s1 in range(n_s):
        if not ok_by_s[s1]:
            continue
        for s2 in range(s1 + 1, n_s):
            dt = ts[s2] - ts[s1]
            if dt <= 0.0:
                continue
            if dt > CHAIN_MAX_DT_S:
                break
            c1 = [i for i in chainable[s1] if (s1, i) in open_tail]
            c2 = [j for j in chainable[s2] if (s2, j) in open_head]
            if not c1 or not c2 or not ok_by_s[s2]:
                continue
            gate = CHAIN_MAX_SPEED_IN_S * dt + 8.0
            A, B = ok_by_s[s1], ok_by_s[s2]
            nn1 = {}
            for i in range(len(A)):
                bj = min(range(len(B)), key=lambda j: _dist(A[i], B[j]))
                if _dist(A[i], B[bj]) <= gate:
                    nn1[i] = bj
            nn2 = {}
            for j in range(len(B)):
                bi = min(range(len(A)), key=lambda i: _dist(A[i], B[j]))
                if _dist(A[bi], B[j]) <= gate:
                    nn2[j] = bi
            for i in c1:
                j = nn1.get(i)
                if j is None or j not in c2 or nn2.get(j) != i:
                    continue
                if (i in parked_sets[s1] or j in parked_sets[s2]) and (s2 != s1 + 1 or _dist(A[i], B[j]) >= PARKED_MAX_STEP_IN):
                    continue
                mx, my = 0.5 * (A[i]["fx"] + B[j]["fx"]), 0.5 * (A[i]["fy"] + B[j]["fy"])
                if any(
                    any(math.hypot(o["fx"] - mx, o["fy"] - my) < ISO_DIST_IN for o in samples[k]["dets"])
                    for k in range(s1 + 1, s2)
                ):
                    continue
                nxt_link[(s1, i)] = (s2, j)
                prv_link[(s2, j)] = (s1, i)
                open_tail.remove((s1, i))
                open_head.remove((s2, j))

    # Extract Pass 1 chains and guarantee every seed detection belongs to a chain.
    raw_chains: list[list[tuple[int, int]]] = []
    used: dict[tuple[int, int], int] = {}
    seed_key_set = set(seed_keys.values())

    for si in range(n_s):
        for di in sorted(chainable[si]):
            k = (si, di)
            if k in used or k in prv_link:
                continue
            keys: list[tuple[int, int]] = []
            cur: tuple[int, int] | None = k
            while cur is not None:
                keys.append(cur)
                cur = nxt_link.get(cur)
            if len(keys) == 1 and ok_by_s[si][di]["conf"] < 0.35 and k not in seed_key_set:
                continue
            cid = len(raw_chains)
            raw_chains.append(keys)
            for item in keys:
                used[item] = cid

    for sk in seed_keys.values():
        if sk not in used:
            cid = len(raw_chains)
            raw_chains.append([sk])
            used[sk] = cid

    # Pass 2: unambiguous close-contact chains for remaining non-merged `ok` detections.
    def _in_merge(si: int, d: dict) -> bool:
        return any(box_iou(d["box"], m["box"]) >= 0.30 for m in merged_by_s[si])

    free = [[di for di in range(len(ok_by_s[si])) if (si, di) not in used] for si in range(n_s)]
    c_nxt: dict[tuple[int, int], tuple[int, int]] = {}
    c_prv: set[tuple[int, int]] = set()

    for s1 in range(n_s - 1):
        s2 = s1 + 1
        if ts[s2] - ts[s1] > CHAIN_MAX_DT_S or not free[s1] or not free[s2]:
            continue
        A, B = ok_by_s[s1], ok_by_s[s2]
        free2 = set(free[s2])
        for i in free[s1]:
            if _in_merge(s1, A[i]):
                continue
            fwd = sorted(((box_iou(A[i]["box"], b["box"]), j) for j, b in enumerate(B)), reverse=True)
            if not fwd or fwd[0][0] < CONTACT_MIN_IOU or (len(fwd) > 1 and fwd[1][0] >= CONTACT_MAX_RUNNER_IOU):
                continue
            j = fwd[0][1]
            if j not in free2 or _in_merge(s2, B[j]):
                continue
            bwd = sorted((box_iou(a["box"], B[j]["box"]) for a in A), reverse=True)
            if len(bwd) > 1 and bwd[1] >= CONTACT_MAX_RUNNER_IOU:
                continue
            c_nxt[(s1, i)] = (s2, j)
            c_prv.add((s2, j))

    contact_cids: set[int] = set()
    for si in range(n_s):
        for di in free[si]:
            k = (si, di)
            if k in c_prv or k in used:
                continue
            keys = []
            cur = k
            while cur is not None:
                keys.append(cur)
                cur = c_nxt.get(cur)
            if len(keys) == 1 and ok_by_s[si][di]["conf"] < 0.35:
                continue
            cid = len(raw_chains)
            raw_chains.append(keys)
            contact_cids.add(cid)
            for item in keys:
                used[item] = cid

    # Build sorted tracklet dicts and map seed tracklet IDs.
    order = sorted(
        range(len(raw_chains)),
        key=lambda cid: (ts[raw_chains[cid][0][0]], ts[raw_chains[cid][-1][0]], ok_by_s[raw_chains[cid][0][0]][raw_chains[cid][0][1]]["fx"]),
    )
    old_to_new = {old: new for new, old in enumerate(order)}
    seed_trk_ids = [old_to_new[used[seed_keys[k]]] if k in seed_keys else -1 for k in range(len(seed_dets))]
    if any(i < 0 for i in seed_trk_ids):
        raise RuntimeError(f"Seed tracklet mapping incomplete: {seed_trk_ids}")

    tracklets: list[dict] = []
    for tid, old_cid in enumerate(order):
        ch = [{**ok_by_s[si][di], "t": ts[si]} for si, di in raw_chains[old_cid]]
        tracklets.append({
            "id": tid,
            "start_t": ch[0]["t"],
            "end_t": ch[-1]["t"],
            "start_pos": (ch[0]["fx"], ch[0]["fy"]),
            "end_pos": (ch[-1]["fx"], ch[-1]["fy"]),
            "start_vel": _endpoint_vel(ch, True),
            "end_vel": _endpoint_vel(ch, False),
            "contact": old_cid in contact_cids,
            "obs": ch,
        })
    return tracklets, seed_trk_ids


def build_edges(tracklets: list[dict]) -> list[tuple[int, int, float, float]]:
    """Build directed non-teleportation edges (u, v, dt_s, kin_cost) — audit C5 backward-break fixed."""
    n = len(tracklets)
    edges: list[tuple[int, int, float, float]] = []
    seen: set[tuple[int, int]] = set()
    out_deg = [0] * n
    in_deg = [0] * n

    def score(u: dict, v: dict, dt: float, strict: bool) -> float | None:
        ux, uy = u["end_pos"]
        vx, vy = v["start_pos"]
        d_raw = math.hypot(vx - ux, vy - uy)
        max_d = (82.0 * dt + 14.0) if strict else (VMAX_IN_S * dt + 22.0)
        if d_raw > max_d:
            return None
        cdt = min(dt, 0.32)
        d_coast = math.hypot(vx - (ux + u["end_vel"][0] * cdt), vy - (uy + u["end_vel"][1] * cdt))
        d_eff = min(d_raw, d_coast + 2.0)
        excess = max(0.0, d_eff - (45.0 * dt + 8.0))
        return 1.8 * dt + 0.12 * d_eff + 1.2 * excess

    def add(u_i: int, v_i: int, dt: float, kc: float) -> None:
        if (u_i, v_i) not in seen:
            seen.add((u_i, v_i))
            edges.append((u_i, v_i, dt, kc))
            out_deg[u_i] += 1
            in_deg[v_i] += 1

    for u_i, u in enumerate(tracklets):
        long_cands: list[tuple[float, int, float]] = []
        for v_i in range(u_i + 1, n):
            v = tracklets[v_i]
            dt = v["start_t"] - u["end_t"]
            if dt <= 0.0:
                continue
            if dt > MAX_EDGE_DT_S:
                break  # valid: tracklets are sorted by start_t
            kc = score(u, v, dt, strict=True)
            if kc is None:
                continue
            if dt <= 3.0:
                add(u_i, v_i, dt, kc)
            else:
                long_cands.append((kc, v_i, dt))
        for kc, v_i, dt in sorted(long_cands)[:14]:
            add(u_i, v_i, dt, kc)

    # Dead-end forward fallback
    for u_i, u in enumerate(tracklets):
        if out_deg[u_i] > 0:
            continue
        cands = []
        for v_i in range(u_i + 1, n):
            v = tracklets[v_i]
            dt = v["start_t"] - u["end_t"]
            if dt <= 0.0:
                continue
            if dt > FALLBACK_EDGE_DT_S:
                break
            kc = score(u, v, dt, strict=False)
            if kc is not None:
                cands.append((kc, v_i, dt))
        for kc, v_i, dt in sorted(cands)[:6]:
            add(u_i, v_i, dt, kc)

    # Orphan backward fallback (audit C5: NEVER break on dt because end_t is not sorted!)
    for v_i, v in enumerate(tracklets):
        if in_deg[v_i] > 0:
            continue
        cands = []
        for u_i in range(v_i - 1, -1, -1):
            u = tracklets[u_i]
            dt = v["start_t"] - u["end_t"]
            if dt <= 0.0 or dt > FALLBACK_EDGE_DT_S:
                continue
            kc = score(u, v, dt, strict=False)
            if kc is not None:
                cands.append((kc, u_i, dt))
        for kc, u_i, dt in sorted(cands)[:6]:
            add(u_i, v_i, dt, kc)
    return edges


def infer_alliance_left(
    seed_trk_ids: Sequence[int],
    match_teams: dict[str, list[str]],
    anchors: dict[int, dict] | None,
) -> str:
    """Infer whether Red or Blue starts on the camera's left (fx < 0) from sign evidence (audit C1)."""
    if len(seed_trk_ids) != 4 or not anchors:
        return "red"
    reds = [str(t) for t in match_teams.get("red", [])]
    blues = [str(t) for t in match_teams.get("blue", [])]
    left_ids, right_ids = seed_trk_ids[:2], seed_trk_ids[2:]

    def _side_score(left_teams: list[str], right_teams: list[str]) -> float:
        sc = 0.0
        for tid in left_ids:
            t_ll = anchors.get(tid, {}).get("team_ll", {})
            sc += max((float(t_ll.get(t, 0.0)) for t in left_teams), default=0.0)
        for tid in right_ids:
            t_ll = anchors.get(tid, {}).get("team_ll", {})
            sc += max((float(t_ll.get(t, 0.0)) for t in right_teams), default=0.0)
        return sc

    return "blue" if _side_score(blues, reds) > _side_score(reds, blues) + 0.5 else "red"


def solve_milp_paths(
    tracklets: list[dict],
    edges: list[tuple[int, int, float, float]],
    seed_trk_ids: Sequence[int],
    match_teams: dict[str, list[str]],
    *,
    anchors: dict[int, dict] | None = None,
    alliance_left: str | None = None,
    w_cov: float = 1.4,
    w_plate: float = 4.0,
) -> tuple[dict[str, list[int]], str]:
    """Solve N vertex-disjoint robot paths using HiGHS MILP (`scipy.optimize.milp`)."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    team_list: list[tuple[str, str]] = [
        (str(tm), al) for al in ("red", "blue") for tm in match_teams.get(al, [])
    ]
    K = len(team_list)
    if K == 0 or len(seed_trk_ids) != K:
        raise ValueError(f"Expected {K} seeds for teams {team_list}, got {len(seed_trk_ids)}")

    side_left = alliance_left or infer_alliance_left(seed_trk_ids, match_teams, anchors)
    n = len(tracklets)
    max_t = max(tr["end_t"] for tr in tracklets)
    seed_set = set(seed_trk_ids)

    node_cost = np.zeros((n, K), dtype=np.float64)
    for u_i, tr in enumerate(tracklets):
        n_obs = len(tr["obs"])
        avg_conf = sum(o["conf"] for o in tr["obs"]) / max(n_obs, 1)
        cov_rew = w_cov * n_obs * (0.5 + 0.5 * avg_conf) + (200.0 if u_i in seed_set else 0.0)
        t_ll = (anchors or {}).get(tr["id"], {}).get("team_ll", {})
        for k, (tm, _al) in enumerate(team_list):
            plate_bonus = w_plate * float(np.clip(float(t_ll.get(tm, 0.0)), -12.0, 12.0))
            node_cost[u_i, k] = -cov_rew - plate_bonus

    edge_cost = np.array([kc for _, _, _, kc in edges], dtype=np.float64)

    # Source connections: for 4-robot match, split seeds by inferred alliance side; else allow any seed.
    src_edges: list[tuple[int, int, float]] = []
    if K == 4 and len(match_teams.get("red", [])) == 2 and len(match_teams.get("blue", [])) == 2:
        left_seeds, right_seeds = list(seed_trk_ids[:2]), list(seed_trk_ids[2:])
        for k, (_tm, al) in enumerate(team_list):
            cands = left_seeds if al == side_left else right_seeds
            for u_i in cands:
                src_edges.append((k, u_i, 0.0))
    else:
        for k in range(K):
            for u_i in seed_trk_ids:
                src_edges.append((k, u_i, 0.0))

    sink_edges = [(k, u_i, 1.6 * max(0.0, max_t - tr["end_t"])) for k in range(K) for u_i, tr in enumerate(tracklets)]

    E, S, T = len(edges), len(src_edges), len(sink_edges)
    off_y, off_s, off_t, off_e = 0, K * n, K * n + S, K * n + S + T
    n_vars = off_e + K * E

    c = np.zeros(n_vars, dtype=np.float64)
    for k in range(K):
        c[off_y + k * n : off_y + (k + 1) * n] = node_cost[:, k]
        c[off_e + k * E : off_e + (k + 1) * E] = edge_cost
    for idx, (_k, _u, sc) in enumerate(src_edges):
        c[off_s + idx] = sc
    for idx, (_k, _u, tc) in enumerate(sink_edges):
        c[off_t + idx] = tc

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    lbs: list[float] = []
    ubs: list[float] = []
    r_idx = 0

    def add_row(entries: list[tuple[int, float]], lb: float, ub: float) -> None:
        nonlocal r_idx
        for col, val in entries:
            rows.append(r_idx)
            cols.append(col)
            vals.append(val)
        lbs.append(lb)
        ubs.append(ub)
        r_idx += 1

    for k in range(K):
        add_row([(off_s + i, 1.0) for i, (sk, _, _) in enumerate(src_edges) if sk == k], 1.0, 1.0)
        add_row([(off_t + i, 1.0) for i, (tk, _, _) in enumerate(sink_edges) if tk == k], 1.0, 1.0)

    in_e: list[list[int]] = [[] for _ in range(n)]
    out_e: list[list[int]] = [[] for _ in range(n)]
    for e_i, (u_i, v_i, _, _) in enumerate(edges):
        out_e[u_i].append(e_i)
        in_e[v_i].append(e_i)
    src_of: dict[tuple[int, int], list[int]] = {}
    for i, (k, u_i, _) in enumerate(src_edges):
        src_of.setdefault((k, u_i), []).append(i)
    sink_of: dict[tuple[int, int], list[int]] = {}
    for i, (k, u_i, _) in enumerate(sink_edges):
        sink_of.setdefault((k, u_i), []).append(i)

    for k in range(K):
        for u_i in range(n):
            y_col = off_y + k * n + u_i
            add_row(
                [(y_col, -1.0)]
                + [(off_s + i, 1.0) for i in src_of.get((k, u_i), [])]
                + [(off_e + k * E + e_i, 1.0) for e_i in in_e[u_i]],
                0.0, 0.0,
            )
            add_row(
                [(y_col, -1.0)]
                + [(off_t + i, 1.0) for i in sink_of.get((k, u_i), [])]
                + [(off_e + k * E + e_i, 1.0) for e_i in out_e[u_i]],
                0.0, 0.0,
            )

    for u_i in range(n):
        add_row([(off_y + k * n + u_i, 1.0) for k in range(K)], 1.0 if u_i in seed_set else 0.0, 1.0)

    A = csc_matrix((vals, (rows, cols)), shape=(r_idx, n_vars))
    res = milp(
        c=c,
        integrality=np.ones(n_vars, dtype=np.int32),
        bounds=Bounds(np.zeros(n_vars), np.ones(n_vars)),
        constraints=LinearConstraint(A, np.array(lbs), np.array(ubs)),
    )
    if not res.success:
        raise RuntimeError(f"MILP failed: {res.message}")

    x = np.rint(res.x).astype(int)
    out: dict[str, list[int]] = {}
    for k, (tm, _al) in enumerate(team_list):
        cur = next(u_i for i, (sk, u_i, _) in enumerate(src_edges) if sk == k and x[off_s + i] == 1)
        chain = []
        while True:
            chain.append(cur)
            nxt = next((edges[e_i][1] for e_i in out_e[cur] if x[off_e + k * E + e_i] == 1), None)
            if nxt is None:
                break
            cur = nxt
        out[tm] = chain
    return out, side_left


def _interp_tracks(
    base: dict[str, dict[float, dict]],
    ts_sorted: list[float],
    team_alliance: dict[str, str],
    max_hold_s: float,
) -> dict[str, dict[float, dict]]:
    out: dict[str, dict[float, dict]] = {}
    for tm, by_t in base.items():
        filled = dict(by_t)
        known = sorted(by_t)
        for ta, tb in zip(known, known[1:]):
            dt = tb - ta
            if dt <= 0.12 or dt > max_hold_s:
                continue
            ra, rb = by_t[ta], by_t[tb]
            for t in ts_sorted:
                if ta < t < tb and t not in filled:
                    u = (t - ta) / dt
                    filled[t] = {
                        "t": round(t, 4),
                        "team": tm,
                        "alliance": team_alliance[tm],
                        "x_in": round(ra["x_in"] * (1.0 - u) + rb["x_in"] * u, 2),
                        "y_in": round(ra["y_in"] * (1.0 - u) + rb["y_in"] * u, 2),
                        "box": [round(ra["box"][i] * (1.0 - u) + rb["box"][i] * u, 1) for i in range(4)],
                        "conf": 0.0,
                        "src": "bridge",
                    }
        out[tm] = filled
    return out


def bridge_and_assemble(
    tracklets: list[dict],
    paths: dict[str, list[int]],
    all_times: Sequence[float],
    match_teams: dict[str, list[str]],
    *,
    samples: list[dict] | None = None,
    max_hold_s: float = MAX_HOLD_S,
) -> dict[str, list[dict]]:
    """Expand MILP tracklet chains into per-timestamp tracks, snapping unclaimed `ok` dets and bridging <= max_hold_s."""
    team_alliance = {str(tm): al for al, tms in match_teams.items() for tm in tms}
    ts_sorted = sorted(all_times)
    base: dict[str, dict[float, dict]] = {}
    claimed_boxes: dict[float, list[list[float]]] = {}

    for tm, chain in paths.items():
        by_t: dict[float, dict] = {}
        for u_i in chain:
            for o in tracklets[u_i]["obs"]:
                t = round(float(o["t"]), 4)
                box = [round(float(v), 1) for v in o["box"]]
                by_t[t] = {
                    "t": t,
                    "team": tm,
                    "alliance": team_alliance[tm],
                    "x_in": round(float(o["fx"]), 2),
                    "y_in": round(float(o["fy"]), 2),
                    "box": box,
                    "conf": round(float(o["conf"]), 3),
                    "src": "det",
                }
                claimed_boxes.setdefault(t, []).append(box)
        base[tm] = by_t

    interp = _interp_tracks(base, ts_sorted, team_alliance, max_hold_s)

    # Snap unclaimed `ok` detections that lie cleanly on a bridged path and clear of other robots.
    if samples:
        snapped = {tm: dict(by_t) for tm, by_t in base.items()}
        dets_by_t = {round(float(s["t"]), 4): s["dets"] for s in samples}
        tms = list(paths)
        for t in ts_sorted:
            tk = round(float(t), 4)
            cands = [
                d for d in dets_by_t.get(tk, [])
                if d.get("tag", "ok") == "ok" and not any(box_iou(d["box"], cb) >= 0.45 for cb in claimed_boxes.get(tk, []))
            ]
            if not cands:
                continue
            used_here: set[int] = set()
            for tm in tms:
                if tk in snapped[tm] or tk not in interp[tm]:
                    continue
                pos = interp[tm][tk]
                others = [(interp[o][tk]["x_in"], interp[o][tk]["y_in"]) for o in tms if o != tm and tk in interp[o]]
                best_idx, best_d = None, SNAP_MAX_PATH_IN
                for idx, d in enumerate(cands):
                    if idx in used_here:
                        continue
                    dp = math.hypot(d["fx"] - pos["x_in"], d["fy"] - pos["y_in"])
                    if dp < best_d and all(math.hypot(d["fx"] - ox, d["fy"] - oy) >= SNAP_MIN_OTHER_IN for ox, oy in others):
                        best_d, best_idx = dp, idx
                if best_idx is not None:
                    used_here.add(best_idx)
                    d = cands[best_idx]
                    snapped[tm][tk] = {
                        "t": tk,
                        "team": tm,
                        "alliance": team_alliance[tm],
                        "x_in": round(float(d["fx"]), 2),
                        "y_in": round(float(d["fy"]), 2),
                        "box": [round(float(v), 1) for v in d["box"]],
                        "conf": round(float(d["conf"]), 3),
                        "src": "snap",
                    }
        interp = _interp_tracks(snapped, ts_sorted, team_alliance, max_hold_s)

    return {tm: [interp[tm][t] for t in sorted(interp[tm])] for tm in paths}


def stabilize_tracks_projection(
    tracks: dict[str, list[dict]],
    H: np.ndarray,
    cam_params: Sequence[float],
    *,
    img_shape: tuple[int, int] = (720, 1280),
    shrink_ratio: float = 0.86,
    lens=None,
) -> dict[str, list[dict]]:
    """Re-anchor 2D floor projections when a robot's bbox shrinks asymmetrically from partial occlusion.

    When another robot or a HIVE leg hides one edge of a robot's box (e.g. bottom edge `y2` pushed up
    or side edge `x1`/`x2` clipped inward), the unoccluded opposite edge stays physically valid.
    Anchoring from that visible edge + the robot's own perspective-scaled reference size `(wr_ref, hr_ref)`
    prevents stationary or steady robots from jumping 6-20 in on the 2D field.
    """
    from ftc_stats.field import camera, geometry
    from ftc_stats.field.lens import PLAIN, to_straight
    from .detect import CUBE_HALF_IN, proj_cube_wh

    lens = PLAIN if lens is None else lens

    H_arr = np.asarray(H, dtype=np.float64)
    P = camera.camera_matrix(np.asarray(cam_params, dtype=np.float64), img_shape)

    # Index all boxes per timestamp so we know which frames are cleanly isolated for estimating (wr_ref, hr_ref).
    boxes_by_t: dict[float, list[tuple[str, list[float]]]] = {}
    for tm, pts in tracks.items():
        for p in pts:
            boxes_by_t.setdefault(round(float(p["t"]), 4), []).append((tm, p["box"]))

    out: dict[str, list[dict]] = {}
    for tm, pts in tracks.items():
        if not pts:
            out[tm] = []
            continue
        pts_s = [dict(p) for p in sorted(pts, key=lambda x: float(x["t"]))]

        # Estimate this robot's personal unoccluded (wr, hr) relative to an 18x18x18 in cube.
        wrs: list[float] = []
        hrs: list[float] = []
        for p in pts_s:
            if p.get("src", "det") not in ("det", "snap"):
                continue
            x1, y1, x2, y2 = p["box"]
            if y2 >= 714.0 or x1 <= 2.0 or x2 >= img_shape[1] - 2.0:
                continue
            tk = round(float(p["t"]), 4)
            if any(otm != tm and box_iou(p["box"], ob) >= 0.02 for otm, ob in boxes_by_t.get(tk, [])):
                continue
            ew, eh = proj_cube_wh(P, float(p["x_in"]), float(p["y_in"]), lens=lens)
            if ew > 8.0 and eh > 8.0:
                wrs.append((x2 - x1) / ew)
                hrs.append((y2 - y1) / eh)
        if not wrs:
            out[tm] = pts_s
            continue
        wr_ref = float(np.median(wrs))
        hr_ref = float(np.median(hrs))

        # Walk forward, keeping track of the last reliable (unoccluded) box edges to identify which side clipped.
        prev_box: list[float] | None = None
        prev_fx: float | None = None
        prev_fy: float | None = None
        prev_t: float | None = None

        for p in pts_s:
            t = float(p["t"])
            x1, y1, x2, y2 = (float(v) for v in p["box"])
            bw, bh = x2 - x1, y2 - y1
            fx_cur, fy_cur = float(p["x_in"]), float(p["y_in"])
            if p.get("src", "det") not in ("det", "snap") or prev_box is None or prev_t is None or (t - prev_t) > 1.5:
                prev_box, prev_fx, prev_fy, prev_t = [x1, y1, x2, y2], fx_cur, fy_cur, t
                continue

            # Expected unoccluded pixel size near the last reliable position (immune to the current jump!).
            ew, eh = proj_cube_wh(P, prev_fx, prev_fy, lens=lens)
            w_exp = wr_ref * ew
            h_exp = hr_ref * eh
            px1, py1, px2, py2 = prev_box
            dx1, dx2 = x1 - px1, x2 - px2
            dy1, dy2 = y1 - py1, y2 - py2

            cx_eff = 0.5 * (x1 + x2)
            y2_eff = min(y2, 718.0)
            occ_edges: list[str] = []

            # 1) Bottom edge clipped upward while top edge y1 stayed steady (or moved much less).
            if bh < shrink_ratio * h_exp and dy2 < -4.0 and dy1 > 0.45 * dy2 and y2 < 714.0:
                y2_eff = min(718.0, y1 + h_exp)
                occ_edges.append("bottom")

            # 2) One horizontal edge clipped inward while the opposite edge stayed steady.
            if bw < shrink_ratio * w_exp:
                if dx1 > 4.0 and abs(dx2) < max(5.0, 0.45 * dx1):
                    cx_eff = x2 - 0.5 * w_exp
                    occ_edges.append("left")
                elif dx2 < -4.0 and abs(dx1) < max(5.0, 0.45 * abs(dx2)):
                    cx_eff = x1 + 0.5 * w_exp
                    occ_edges.append("right")

            if occ_edges:
                fx_e, fy_e = geometry.to_field(H_arr, to_straight([cx_eff, y2_eff], lens))
                p["x_in"] = round(float(fx_e), 2)
                p["y_in"] = round(float(fy_e + CUBE_HALF_IN), 2)
                p["occ_edges"] = occ_edges
                # Update previous anchor using reconstructed effective box so multi-frame occlusions stay anchored.
                eff_x1 = cx_eff - 0.5 * (w_exp if ("left" in occ_edges or "right" in occ_edges) else bw)
                eff_x2 = cx_eff + 0.5 * (w_exp if ("left" in occ_edges or "right" in occ_edges) else bw)
                eff_y1 = y1
                eff_y2 = y2_eff
                prev_box = [eff_x1, eff_y1, eff_x2, eff_y2]
                prev_fx, prev_fy, prev_t = p["x_in"], p["y_in"], t
            else:
                prev_box, prev_fx, prev_fy, prev_t = [x1, y1, x2, y2], fx_cur, fy_cur, t

        out[tm] = pts_s
    return out
