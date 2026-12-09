"""Offline check of the windowed rolling solve against the full rolling solve, on recorded detections.

Replays the live solver schedule (a solve every SOLVE_EVERY s of match time on the detections so far; lines newer than
the last written line are written) twice: full solve every time, and windowed once a team solve exists. No sign
anchors in either run (anchor_fn None), so the comparison isolates the window. Reports per-solve cost and, per
written line, the distance to the full run's line for the same robot and time.

  uv run python scripts/window_eval.py --det D/det.json --people D/people.json --reg D/field.json \
      --teams '{"red": [...], "blue": [...]}' [--window-s 30] [--teams-after-s 6] [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from beekeeper.live_solve import solve_chain
from beekeeper.live_window import NoWindow, solve_window

SOLVE_EVERY = 2.0


def _load(p: Path):
    d = json.loads(p.read_text())
    return d["samples"] if isinstance(d, dict) and "samples" in d else d


def run(det, people, reg, teams, window_s, teams_after_s):
    lines, solves, prev, last_t = {}, [], None, -1e9
    t_in = det[0]["t"] + SOLVE_EVERY
    while True:
        ds = [s for s in det if s["t"] <= t_in + 1e-6]
        ps = [s for s in people if s["t"] <= t_in + 1e-6]
        tms = teams if t_in >= teams_after_s else None
        t0 = time.time()
        mode, why = "full", None
        try:
            if window_s and prev is not None:
                try:
                    r = solve_window(ds, ps, tms, reg, None, prev, window_s)
                    mode = "window"
                except NoWindow as e:
                    why = str(e)
                    r = solve_chain(ds, ps, tms, reg, None)
            else:
                r = solve_chain(ds, ps, tms, reg, None)
        except RuntimeError as e:
            solves.append({"t_in": t_in, "status": "no_decision", "reason": str(e)})
            r = None
        if r is not None:
            dt = time.time() - t0
            solves.append({"t_in": t_in, "mode": mode, "why_full": why, "s": round(dt, 3), **r.get("window", {})})
            new_last = last_t
            for key, rows in r["tracks"].items():
                for row in rows:
                    if row["t"] > last_t and row.get("x_in") is not None:
                        lines[(key, round(row["t"], 4))] = (row["x_in"], row["y_in"])
                        new_last = max(new_last, row["t"])
            last_t = new_last
            prev = r
        if t_in >= det[-1]["t"]:
            break
        t_in = min(t_in + SOLVE_EVERY, det[-1]["t"])
    return lines, solves


def score(lines: dict, fin: dict) -> dict:
    """Per line: distance to the nearest final robot (position, identity-free), whether that robot is the labelled one
    (identity), and whether it has the labelled robot's alliance. Lines from match t >= 40 s only (as the golden test)."""
    al = {}
    near, same, same_al = [], [], []
    for (tm, t), (x, y) in lines.items():
        if t < 40:
            continue
        at = {k: rows[t] for k, rows in fin.items() if t in rows}
        if not at or tm not in at:
            continue
        d = {k: math.hypot(x - r["x_in"], y - r["y_in"]) for k, r in at.items()}
        k = min(d, key=d.get)
        near.append(d[k])
        same.append(k == tm)
        same_al.append(at[k]["alliance"] == at[tm]["alliance"])
    near.sort()
    n = len(near)
    return {"n": n, "nearest_median_in": near[n // 2] if n else None, "nearest_p95_in": near[int(.95 * (n - 1))] if n else None,
            "same_robot": sum(same) / n if n else None, "same_alliance": sum(same_al) / n if n else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", type=Path, required=True)
    ap.add_argument("--people", type=Path, required=True)
    ap.add_argument("--reg", type=Path, required=True)
    ap.add_argument("--teams", required=True)
    ap.add_argument("--window-s", type=float, default=30.0)
    ap.add_argument("--teams-after-s", type=float, default=6.0)
    ap.add_argument("--final", type=Path, help="final tracks.json (full frozen tracker, with signs) to score both runs against")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    det, people, reg, teams = _load(a.det), _load(a.people), json.loads(a.reg.read_text()), json.loads(a.teams)
    full_lines, full_solves = run(det, people, reg, teams, None, a.teams_after_s)
    win_lines, win_solves = run(det, people, reg, teams, a.window_s, a.teams_after_s)
    d = sorted(math.hypot(x - full_lines[k][0], y - full_lines[k][1]) for k, (x, y) in win_lines.items() if k in full_lines)
    q = lambda v, p: v[int(p * (len(v) - 1))] if v else None  # noqa: E731
    late = lambda ss: [s["s"] for s in ss if "s" in s and s["t_in"] >= det[-1]["t"] - 20]  # noqa: E731
    rep = {
        "window_s": a.window_s, "lines_full": len(full_lines), "lines_window": len(win_lines), "lines_compared": len(d),
        "dist_in": {"median": q(d, .5), "p95": q(d, .95), "max": d[-1] if d else None,
                    "share_within_6in": sum(v <= 6 for v in d) / len(d) if d else None},
        "solve_s_last20s": {"full": late(full_solves), "window": late(win_solves)},
        "window_solves": sum(s.get("mode") == "window" for s in win_solves),
        "full_solves_in_window_run": sum(s.get("mode") == "full" for s in win_solves),
        "relabels": sum(s.get("relabels", 0) for s in win_solves),
        "why_full": sorted({s["why_full"] for s in win_solves if s.get("why_full")}),
    }
    if a.final:
        fin = {tm: {round(r["t"], 4): r for r in rows if r.get("x_in") is not None} for tm, rows in json.loads(a.final.read_text())["tracks"].items()}
        rep["vs_final"] = {"full": score(full_lines, fin), "window": score(win_lines, fin)}
    print(json.dumps(rep, indent=1))
    if a.out:
        a.out.write_text(json.dumps({"report": rep, "full_solves": full_solves, "window_solves": win_solves}, indent=1))


if __name__ == "__main__":
    main()
