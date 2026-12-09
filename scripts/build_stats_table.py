"""Build the public per-robot stats table from tracked matches (analytics.json + summary.json per match folder).

One row per robot per match. Values are the tracker's, unchanged. For qualification matches with an FTCScout record,
FTCScout's LEAVE / AUTO PARK / TELEOP PARK (referee entries) and the agreement with the tracks are added. Rows are
never dropped silently: a match without an FTCScout record gets ftcscout_status with the reason.

  uv run python scripts/build_stats_table.py --tracks DIR --ftcscout DIR --run-records R0 R1 --out OUT_DIR
Writes OUT_DIR/robot_match_stats.csv and OUT_DIR/summary.json (counts, agreement, inputs with SHA-256).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from beekeeper.ftcscout_match import find_match, per_station

MID = re.compile(r"^(?P<event>[A-Z0-9]+)-(?P<kind>[QSP])(?P<num>\d+)(?P<suffix>[a-z]?)$")
TOP = ["alliance", "n_samples", "det_pct", "active_coverage_pct", "path_length_in", "speed_mean_in_s", "speed_p95_in_s",
       "accel_p95_in_s2", "own_half_pct", "opp_half_pct", "loading_zone_pct", "hive_range_pct", "mean_hive_dist_in",
       "dead_time_s", "gimbal_dps_p95", "gimbal_dps_max", "collisions_n", "opp_collisions_n", "opp_contact_s",
       "opp_contact_episodes", "partner_contact_s", "pin_episodes_n", "defended_s", "leave", "auto_park", "teleop_park"]
PHASE = ["n_samples", "path_length_in", "speed_mean_in_s", "speed_p95_in_s", "accel_p95_in_s2", "own_half_pct",
         "opp_half_pct", "loading_zone_pct", "hive_range_pct", "mean_hive_dist_in"]
LP = ("leave", "auto_park", "teleop_park")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows_for(folder: Path, fts_dir: Path) -> list[dict]:
    a = json.loads((folder / "analytics.json").read_text())
    s = json.loads((folder / "summary.json").read_text())
    mid = s["match_id"]
    m = MID.match(mid)
    truth, status = {}, "not_a_qualification_match"
    if m and m["kind"] == "Q" and not m["suffix"]:
        f = fts_dir / f"{m['event']}.json"
        if not f.exists():
            status = "no_ftcscout_event_file"
        else:
            try:
                truth = per_station(find_match(f, int(m["num"])))
                status = "ok" if truth else "ftcscout_match_without_scores"
            except KeyError as e:
                status = f"ftcscout_match_not_found: {e}"
    elif m and m["suffix"]:
        status = "voided_or_unofficial_match"
    out = []
    for team, r in sorted(a["per_robot"].items()):
        row = {"match_id": mid, "event": s.get("event"), "team": team, "field_ref": s.get("field_ref"),
               "alliance_left": s.get("alliance_left")}
        row.update({k: r.get(k) for k in TOP})
        for ph in ("auto", "teleop"):
            row.update({f"{ph}_{k}": (r.get(ph) or {}).get(k) for k in PHASE})
        t = truth.get(team)
        row["ftcscout_status"] = status if (status != "ok" or t) else "team_not_in_ftcscout_match"
        for k in LP:
            fv = t.get(k) if t else None
            row[f"ftcscout_{k}"] = fv
            row[f"{k}_agrees"] = None if fv is None or r.get(k) is None else bool(r.get(k)) == bool(fv)
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", type=Path, required=True)
    ap.add_argument("--ftcscout", type=Path, required=True)
    ap.add_argument("--run-records", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    folders = sorted(p.parent for p in a.tracks.glob("*/analytics.json"))
    rows = [r for f in folders for r in rows_for(f, a.ftcscout)]
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "robot_match_stats.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    agree = {k: Counter(r[f"{k}_agrees"] for r in rows) for k in LP}
    summary = {
        "matches": len(folders), "robot_rows": len(rows),
        "events": dict(Counter(r["event"] for r in rows[::4])),
        "match_kinds": dict(Counter(MID.match(r["match_id"])["kind"] if MID.match(r["match_id"]) else "?" for r in rows[::4])),
        "ftcscout_status": dict(Counter(r["ftcscout_status"] for r in rows)),
        "leave_park_agreement": {k: {"agree": c[True], "disagree": c[False], "not_compared": c[None],
                                     "share": round(c[True] / (c[True] + c[False]), 4) if (c[True] + c[False]) else None}
                                 for k, c in agree.items()},
        "run_records": [json.loads(p.read_text()) | {"file_sha256": sha(p)} for p in a.run_records],
        "csv_sha256": sha(a.out / "robot_match_stats.csv"),
    }
    for rr in summary["run_records"]:
        for k in ("clips", "results", "det_weights"):
            rr.pop(k, None)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("matches", "robot_rows", "match_kinds", "ftcscout_status", "leave_park_agreement")}, indent=1))


if __name__ == "__main__":
    main()
