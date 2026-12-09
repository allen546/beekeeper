"""Score live golden runs (scripts/live_golden_run.py folders) as tests/live/test_golden_full.py does, plus delay by
match-time bin, so a full-solve run and a windowed run can be set side by side.

  uv run python scripts/score_live_run.py RUN_DIR [RUN_DIR ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from beekeeper.live_compare import delays, provisional_vs_final, read_lines

GOLD = Path.home() / "Desktop/beekeeper-data/golden/new_CNHAQ1-Q007"


def score(run: Path) -> dict:
    pos = read_lines(run / "live.jsonl")
    fin = json.loads((GOLD / "tracks.json").read_text())["tracks"]
    rows = provisional_vs_final(pos, fin)
    late = [r for r in rows if r["t_from"] >= 40 and r["n_team"]]
    d = delays(pos, json.loads((run / "packets.json").read_text()), json.loads((run / "grow_log.json").read_text()))
    bins: dict[int, list[float]] = {}
    for r in d["rows"]:
        bins.setdefault(int(r["t"] // 20) * 20, []).append(r["total"])
    q = lambda v, p: sorted(v)[int(p * (len(v) - 1))]  # noqa: E731
    steady = [r["total"] for r in d["rows"] if r["t"] >= 40]
    ev = [e for e in read_lines(run / "live.jsonl") if e.get("kind") == "solve"]
    modes: dict[str, int] = {}
    for e in ev:
        modes[e.get("mode", "full (no mode field)")] = modes.get(e.get("mode", "full (no mode field)"), 0) + 1
    return {
        "run": str(run),
        "late_bins_same_identity_min": min(r["same_identity"] for r in late) if late else None,
        "late_bins_median_in_max": max(r["median_in"] for r in late) if late else None,
        "test_bar": "same_identity >= 0.97 and median_in < 1.0 in every bin from 40 s; steady delay median < 4.0 s",
        "bins": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in ("t_from", "n_team", "same_identity", "median_in", "p95_in")} for r in rows],
        "delay_steady_median": q(steady, .5), "delay_steady_p95": q(steady, .95),
        "delay_by_bin": {k: {"median": round(q(v, .5), 2), "p95": round(q(v, .95), 2), "n": len(v)} for k, v in sorted(bins.items())},
        "solve_s_last5": [round(e.get("solve_total_s", 0), 2) for e in ev[-5:]],
        "modes": modes,
        "relabels": sum(e.get("window", {}).get("relabels", 0) for e in ev),
        "relabel_solves": [e["t_in"] for e in ev if e.get("window", {}).get("relabels")],
    }


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(json.dumps(score(Path(p)), indent=1))
