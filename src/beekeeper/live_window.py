"""I4 part 6: the windowed rolling solve. Bounded cost per solve, so the live delay does not grow with match time.

Why: the full rolling solve (`live_solve.solve_chain`) runs the frozen chain on every detection since match start.
Its cost grows with match time (smoke run 3, 2026-12-09: 0.57 s per solve at the start, 3.29 s at the end), and the
delay of a position line is about two solve times. Allen (2026-12-09): fix it.

What: the same frozen functions (clean_dets, build_tracklets, the cached sign anchors, build_edges, solve_milp_paths,
bridge_and_assemble, stabilize_tracks_projection, apply_hidden), run only on the last `window_s` of detections.
The seeds are not found by `seed_starts`: they are the 4 robots' own detections at a seed time near the window
start, taken from the previous solve's tracks (rows with src "det" whose box equals one cleaned detection there).
Identity comes from the previous solve: the alliance side is passed in, and each path is named by the team its seed
belonged to (`relabels` counts the paths the solver had put on the partner's seed). A team that had the "team"
identity keeps it (the full solve would also see that sign read on the same chain). Rows before the seed time are
the previous solve's rows, unchanged.

Limits: a live identity error before the window is not corrected live; the final pass (full frozen tracker) is the
result. No window -> `NoWindow` with the reason; the caller runs the full solve and records why.
"""
from __future__ import annotations

import copy
import time
from typing import Callable

import numpy as np

from beekeeper.live_solve import path_labels
from ftc_stats.field.lens import lens_of
from ftc_stats.track.hidden import apply_hidden
from ftc_stats.track.occluder import floor_fn
from ftc_stats.track.solve import (
    bridge_and_assemble, build_edges, build_tracklets, clean_dets, solve_milp_paths, stabilize_tracks_projection,
)

SEARCH_S = 10.0   # seed time: the latest sample in [t_last - window_s - SEARCH_S, t_last - window_s] where all robots match


class NoWindow(Exception):
    """The windowed solve cannot start here (reason in the message); run the full solve."""


def _box_key(box) -> tuple:
    return tuple(round(float(v), 1) for v in box)


def find_seeds(clean_samples: list[dict], prev_tracks: dict[str, list[dict]], t_from: float, t_to: float):
    """Latest sample time in [t_from, t_to] where every robot of `prev_tracks` has a src "det" row whose box equals
    exactly one distinct `ok` cleaned detection. Returns (sample index, {team: det}) or raises NoWindow."""
    rows_at = {tm: {round(r["t"], 4): r for r in rows} for tm, rows in prev_tracks.items()}
    for si in range(len(clean_samples) - 1, -1, -1):
        t = float(clean_samples[si]["t"])
        if t > t_to:
            continue
        if t < t_from:
            break
        by_box: dict[tuple, list[dict]] = {}
        for d in clean_samples[si]["dets"]:
            if d.get("tag", "ok") == "ok":
                by_box.setdefault(_box_key(d["box"]), []).append(d)
        seeds = {}
        for tm, rows in rows_at.items():
            r = rows.get(round(t, 4))
            if r is None or r.get("src") != "det" or r.get("box") is None:
                break
            hit = by_box.get(_box_key(r["box"]), [])
            if len(hit) != 1:
                break
            seeds[tm] = hit[0]
        if len(seeds) == len(rows_at) and len({id(d) for d in seeds.values()}) == len(seeds):
            return si, seeds
    raise NoWindow(f"no sample in [{t_from:.2f}, {t_to:.2f}] s where all {len(prev_tracks)} robots have a matching det row")


def solve_window(det_samples: list[dict], people_samples: list[dict], teams: dict[str, list[str]], reg: dict,
                 anchor_fn: Callable[[list[dict], set[int], dict], dict] | None, prev: dict, window_s: float) -> dict:
    """Windowed solve. `prev` is the previous ok result (keys tracks, labels, alliance_left, teams, identity).
    Returns the same keys as `solve_chain`, with whole-match `tracks` (prefix from `prev`) and a `window` record."""
    if not teams or prev.get("identity") != "team" or prev.get("teams") != teams:
        raise NoWindow("previous solve is not a team solve with the same teams")
    team_alliance = {tm: al for al, tms in teams.items() for tm in tms}
    if set(prev["tracks"]) != set(team_alliance):
        raise NoWindow("previous tracks do not cover the teams")
    tm_: dict[str, float] = {}
    t0 = time.time()
    t_last = float(det_samples[-1]["t"])
    t_to = t_last - window_s
    if t_to - SEARCH_S < float(det_samples[0]["t"]):
        raise NoWindow(f"match so far ({t_last:.1f} s) is shorter than the window plus the seed search")
    lo = next(i for i, s in enumerate(det_samples) if float(s["t"]) >= t_to - SEARCH_S - 1e-6)
    clean = [{"t": s["t"], "dets": clean_dets(s["dets"])} for s in det_samples[lo:]]
    si, seed_of = find_seeds(clean, prev["tracks"], t_to - SEARCH_S, t_to)
    t_seed = float(clean[si]["t"])
    win = clean[si:]
    left = prev["alliance_left"]
    right = "blue" if left == "red" else "red"
    order = list(teams[left]) + list(teams[right])          # solve_milp_paths: seeds[:2] go to the left alliance
    trks, seed_ids = build_tracklets(win, t_seed, [seed_of[tm] for tm in order])
    tm_["tracklets_s"] = time.time() - t0
    t0 = time.time()
    anchors = anchor_fn(trks, set(seed_ids), teams) if anchor_fn else {}
    tm_["signs_s"] = time.time() - t0
    t0 = time.time()
    edges = build_edges(trks)
    raw_paths, alliance_left = solve_milp_paths(trks, edges, seed_ids, teams, anchors=anchors, alliance_left=left)
    paths, relabels = {}, 0
    for tm, chain in raw_paths.items():
        owner = order[seed_ids.index(chain[0])]
        relabels += owner != tm
        paths[owner] = chain
    labels = path_labels(trks, paths, seed_ids, anchors, "team")
    for tm in labels:
        if prev["labels"].get(tm, (None, None))[1] == "team":
            labels[tm] = (tm, "team")
    tracks = bridge_and_assemble(trks, paths, [s["t"] for s in win], teams, samples=win)
    tracks = stabilize_tracks_projection(tracks, np.asarray(reg["H"], dtype=np.float64), reg["camera"]["params"], lens=lens_of(reg))
    tm_["solve_s"] = time.time() - t0
    solver_tracks = copy.deepcopy(tracks)
    t0 = time.time()
    raw_win = [s for s in det_samples[lo:] if float(s["t"]) >= t_seed - 1e-6]
    ppl_win = [s for s in people_samples if float(s["t"]) >= t_seed - 1e-6]
    tracks, hidden_log = apply_hidden(tracks, raw_win, ppl_win, floor_of=floor_fn(reg))
    tm_["hidden_s"] = time.time() - t0
    cut = round(t_seed, 4)
    merged = {tm: [r for r in prev["tracks"][tm] if round(r["t"], 4) < cut] + tracks.get(tm, []) for tm in team_alliance}
    return {"tracks": merged, "tracks_solver": solver_tracks, "alliance_left": alliance_left, "hidden_log": hidden_log,
            "identity": "team", "teams": teams, "timings": tm_, "labels": labels,
            "window": {"t_seed": t_seed, "n_samples": len(win), "n_tracklets": len(trks), "relabels": relabels}}
