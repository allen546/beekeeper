"""Measurements on a live run folder (see scripts/live_golden_run.py): equality checks, provisional vs final, delay."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def read_lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def bytes_equal(a: Path, b: Path) -> tuple[bool, str]:
    da, db = Path(a).read_bytes(), Path(b).read_bytes()
    if da == db:
        return True, f"identical, {len(da)} bytes"
    n = next((i for i, (x, y) in enumerate(zip(da, db)) if x != y), min(len(da), len(db)))
    return False, f"first difference at byte {n} of {len(da)} / {len(db)}"


def _pct(v: list[float], q: float) -> float:
    return float(np.percentile(v, q)) if v else float("nan")


def provisional_vs_final(pos: list[dict], final_tracks: dict[str, list[dict]], bin_s: float = 20.0) -> list[dict]:
    """Per match-time bin: share of team-identity positions whose nearest final robot (same t) is the labeled team,
    and median / p95 distance (inches) to the final position of the labeled team. Seed rows: distance to the
    nearest final robot only (their labels S1..S4 are not teams)."""
    fin = {tm: {round(r["t"], 4): r for r in rows} for tm, rows in final_tracks.items()}
    bins: dict[int, dict] = {}
    for p in pos:
        if p.get("kind") != "pos" or p.get("x_in") is None:
            continue
        t = round(p["t"], 4)
        at = {tm: rows[t] for tm, rows in fin.items() if t in rows and rows[t].get("x_in") is not None}
        if not at:
            continue
        d = {tm: math.hypot(p["x_in"] - r["x_in"], p["y_in"] - r["y_in"]) for tm, r in at.items()}
        b = bins.setdefault(int(math.floor(p["t"] / bin_s)), {"team": [], "same_id": [], "team_d": [], "seed_d": []})
        if p["identity"] == "team" and p["robot"] in d:
            b["team"].append(1)
            b["same_id"].append(1 if min(d, key=d.get) == p["robot"] else 0)
            b["team_d"].append(d[p["robot"]])
        elif p["identity"] == "seed":
            b["seed_d"].append(min(d.values()))
    out = []
    for k in sorted(bins):
        b = bins[k]
        out.append({"t_from": k * bin_s, "t_to": (k + 1) * bin_s, "n_team": len(b["team"]),
                    "same_identity": (sum(b["same_id"]) / len(b["same_id"])) if b["same_id"] else None,
                    "median_in": _pct(b["team_d"], 50), "p95_in": _pct(b["team_d"], 95),
                    "n_seed": len(b["seed_d"]), "seed_median_in": _pct(b["seed_d"], 50), "seed_p95_in": _pct(b["seed_d"], 95)})
    return out


def per_robot(pos: list[dict], final_tracks: dict[str, list[dict]]) -> dict[str, dict]:
    fin = {tm: {round(r["t"], 4): r for r in rows} for tm, rows in final_tracks.items()}
    out = {}
    for tm in final_tracks:
        rows = [p for p in pos if p.get("kind") == "pos" and p["identity"] == "team" and p["robot"] == tm and p.get("x_in") is not None]
        same, dist = [], []
        for p in rows:
            t = round(p["t"], 4)
            at = {k: r for k, r in fin.items() if t in r and r[t].get("x_in") is not None}
            if tm not in at:
                continue
            d = {k: math.hypot(p["x_in"] - r[t]["x_in"], p["y_in"] - r[t]["y_in"]) for k, r in at.items()}
            same.append(1 if min(d, key=d.get) == tm else 0)
            dist.append(d[tm])
        out[tm] = {"n": len(same), "same_identity": sum(same) / len(same) if same else None,
                   "median_in": _pct(dist, 50), "p95_in": _pct(dist, 95)}
    return out


def delays(pos: list[dict], packets: list, grow_log: list) -> dict:
    """Delay per position line = wall_written - wall time the file held the frame's own packet. Parts: decode
    (frame yielded - bytes), detect (detections done - frame yielded; includes batching and waiting for the
    registration), wait (until the solve started), solve, write."""
    pk = sorted(packets, key=lambda r: r[0])
    gl = grow_log

    def bytes_wall(pts: float) -> float | None:
        row = min(pk, key=lambda r: abs(r[0] - pts))
        if abs(row[0] - pts) > 2e-3:
            return None
        end = row[2]
        return next((w for off, w in gl if off >= end), None)

    rows = []
    for p in pos:
        if p.get("kind") != "pos" or p.get("wall_frame") is None:
            continue
        bw = bytes_wall(p["pts"])
        if bw is None:
            continue
        rows.append({"t": p["t"], "total": p["wall_written"] - bw, "decode": p["wall_frame"] - bw,
                     "detect": p["wall_detect"] - p["wall_frame"], "wait": p["wall_solve_start"] - p["wall_detect"],
                     "solve": p["wall_solve_end"] - p["wall_solve_start"], "write": p["wall_written"] - p["wall_solve_end"]})
    res = {"n": len(rows)}
    for part in ("total", "decode", "detect", "wait", "solve", "write"):
        v = [r[part] for r in rows]
        res[part] = {"median": _pct(v, 50), "p95": _pct(v, 95)}
    return {"all": res, "rows": rows}
