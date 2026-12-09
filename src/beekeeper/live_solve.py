"""I4 part 4: the frozen solve chain on detections, one function for the rolling solve and the final pass.

`solve_chain` runs, in the order of `batch.run_match`: clean_dets, seed_starts, build_tracklets, anchor_tracklets,
build_edges, solve_milp_paths, bridge_and_assemble, stabilize_tracks_projection, apply_hidden. Only the anchor
step is injected (`anchor_fn`): the final pass passes the frozen `anchor_tracklets` on the clip file; the rolling
solve passes the cached version (live_signs.SignCache.anchor).

Seed mode (no teams yet): placeholder robots S1..S4 (left to right at the seed time, `identity: seed`), no signs.
"""
from __future__ import annotations

import copy
import time
from typing import Callable

import numpy as np

from ftc_stats.field.lens import lens_of
from ftc_stats.track.hidden import apply_hidden
from ftc_stats.track.signs import CTC_ACCEPT
from ftc_stats.track.occluder import floor_fn
from ftc_stats.track.solve import (
    bridge_and_assemble, build_edges, build_tracklets, clean_dets, seed_starts, solve_milp_paths,
    stabilize_tracks_projection,
)

SEED_TEAMS = {"red": ["S1", "S2"], "blue": ["S3", "S4"]}


def path_labels(trks: list[dict], paths: dict[str, list[int]], seed_ids: list[int], anchors: dict, identity: str) -> dict:
    """Per robot key of `paths`: (label, identity). A robot is "team" only when a tracklet on its path has a decisive sign
    read for that team (team_ll >= CTC_ACCEPT, the frozen accept margin); else it is labelled by its seed (S1..S4, left to
    right at the seed time) with identity "seed": the team name would be a guess."""
    out = {}
    for tm, chain in paths.items():
        k = seed_ids.index(chain[0]) if chain and chain[0] in seed_ids else None
        seed_label = f"S{k + 1}" if k is not None else f"S?{tm}"
        ev = max((anchors.get(trks[u]["id"], {}).get("team_ll", {}).get(tm, 0.0) for u in chain), default=0.0)
        out[tm] = (tm, "team") if (identity == "team" and ev >= CTC_ACCEPT) else (seed_label, "seed")
    return out


def solve_chain(det_samples: list[dict], people_samples: list[dict], teams: dict[str, list[str]] | None, reg: dict,
                anchor_fn: Callable[[list[dict], set[int], dict], dict] | None):
    """Return dict(tracks, tracks_solver, alliance_left, hidden_log, identity, timings). Raises RuntimeError when
    the frozen functions cannot decide (for example no 4 seeds yet); the caller reports it, never guesses."""
    tm: dict[str, float] = {}
    identity = "team" if teams else "seed"
    use_teams = teams if teams else SEED_TEAMS
    n_robots = sum(len(v) for v in use_teams.values())
    t0 = time.time()
    samples = [{"t": s["t"], "dets": clean_dets(s["dets"])} for s in det_samples]
    seed_t, seed_dets = seed_starts(samples, n_robots, t_start=0.0)
    trks, seed_ids = build_tracklets(samples, seed_t, seed_dets)
    tm["tracklets_s"] = time.time() - t0
    t0 = time.time()
    anchors = anchor_fn(trks, set(seed_ids), use_teams) if (identity == "team" and anchor_fn) else {}
    tm["signs_s"] = time.time() - t0
    t0 = time.time()
    edges = build_edges(trks)
    paths, alliance_left = solve_milp_paths(trks, edges, seed_ids, use_teams, anchors=anchors)
    all_ts = [s["t"] for s in samples]
    labels = path_labels(trks, paths, seed_ids, anchors, identity)
    tracks = bridge_and_assemble(trks, paths, all_ts, use_teams, samples=samples)
    tracks = stabilize_tracks_projection(tracks, np.asarray(reg["H"], dtype=np.float64), reg["camera"]["params"], lens=lens_of(reg))
    tm["solve_s"] = time.time() - t0
    solver_tracks = copy.deepcopy(tracks)  # apply_hidden may touch rows; batch writes tracks_solver.json before it
    t0 = time.time()
    tracks, hidden_log = apply_hidden(tracks, det_samples, people_samples, floor_of=floor_fn(reg))
    tm["hidden_s"] = time.time() - t0
    return {"tracks": tracks, "tracks_solver": solver_tracks, "alliance_left": alliance_left, "hidden_log": hidden_log,
            "identity": identity, "teams": use_teams, "timings": tm, "labels": labels}
