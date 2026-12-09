"""Compare an overlay-reader events file (beekeeper.overlay_live) with the lab manifest and FTCScout.

  uv run python scripts/overlay_golden.py EVENTS.jsonl [GOLDEN.json]  > table.md

Golden file: tests/data/overlay_live/golden_cnhaq1_q010_q013.json (manifest rows + FTCScout tips; see its note).
Matches are paired by start time (the reader's start vs the manifest's raw_start_s, nearest within 5 s), never by
the identity the reader read, so a wrong read shows up as a mismatch. Prints one row per match plus the TIP change times.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

GOLD = Path(__file__).resolve().parents[1] / "tests" / "data" / "overlay_live" / "golden_cnhaq1_q010_q013.json"


def load_events(path) -> list[dict]:
    return [json.loads(line) for line in open(path)]


def split_matches(ev: list[dict]) -> list[dict]:
    """Group events per match: from a `phase` AUTO to the next `match_summary`."""
    out, cur = [], None
    for e in ev:
        if e["type"] == "match_start":
            cur = {"start": e, "events": [], "updates": []}
            out.append(cur)
        if cur is not None:
            cur["events"].append(e)
            if e["type"] == "match_start_update":
                cur["updates"].append(e)
            if e["type"] == "match_summary":
                cur = None
    return out


def compare(ev: list[dict], gold: dict) -> list[dict]:
    rows = []
    ms = split_matches(ev)
    for g in gold["matches"]:
        m = min(ms, key=lambda m: abs(m["start"]["pts"] - g["raw_start_s"]), default=None)
        if m is None or abs(m["start"]["pts"] - g["raw_start_s"]) > 5:
            rows.append({"match_id": g["match_id"], "found": False})
            continue
        last = (m["updates"] or [m["start"]])[-1]
        ident = next((e for e in m["events"] if e["type"] == "identity"), None)
        summ = next((e for e in m["events"] if e["type"] == "match_summary"), None)
        t0, t1 = m["start"]["robot_icon_pts"] - 1e-3, summ["pts"] if summ else float("inf")  # baseline reads come before match_start
        tips = [e for e in ev if e["type"] == "tip" and t0 <= e["pts"] <= t1]
        rows.append({
            "match_id": g["match_id"], "found": True,
            "video_id": ident["header"].get("label") if ident else None,
            "video_teams": {k: ident["teams"].get(k) for k in ("red", "blue")} if ident else None,
            "teams_ok": bool(ident and ident["teams"]["status"] == "ok"
                             and {k: sorted(ident["teams"][k]) for k in ("red", "blue")} == g["ftcscout_teams"]),
            "start_first": m["start"]["pts"], "start_first_err": m["start"]["err_s"], "start_first_method": m["start"]["method"],
            "start_final": last["pts"], "start_final_err": last["err_s"], "start_final_method": last["method"],
            "manifest_start": g["raw_start_s"], "err_first_s": m["start"]["pts"] - g["raw_start_s"],
            "err_final_s": last["pts"] - g["raw_start_s"],
            "end": next((e["pts"] for e in m["events"] if e["type"] == "match_end"), None), "manifest_end": g["raw_end_s"],
            "tips_video": summ["tips"] if summ else None, "tips_ftcscout": g["ftcscout_tips"],
            "tip_changes": [(e["side"], e["count"], round(e["pts"], 3), round(e["err_s"], 3) if e["err_s"] is not None else None) for e in tips],
            "tip_unread": [(e["side"], e["reason"], round(e["pts"], 2)) for e in ev if e["type"] == "tip_unread" and t0 <= e["pts"] <= t1],
        })
    return rows


def main(argv: list[str]) -> int:
    ev = load_events(argv[1])
    gold = json.load(open(argv[2] if len(argv) > 2 else GOLD))
    rows = compare(ev, gold)
    print("| match | video id | teams = FTCScout | start video (first, method) | start video (final, method) | manifest start | err first / final (s) | end video / manifest | TIPs video red/blue | TIPs FTCScout red/blue |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if not r["found"]:
            print(f"| {r['match_id']} | NOT FOUND | | | | | | | | |")
            continue
        tv, tf = r["tips_video"], r["tips_ftcscout"]
        print(f"| {r['match_id']} | {r['video_id']} | {r['teams_ok']} | {r['start_first']:.3f} +-{r['start_first_err']:.3f} {r['start_first_method']} | "
              f"{r['start_final']:.3f} +-{r['start_final_err']:.3f} {r['start_final_method']} | {r['manifest_start']:.3f} | "
              f"{r['err_first_s']:+.3f} / {r['err_final_s']:+.3f} | {r['end']:.3f} / {r['manifest_end']:.3f} | "
              f"{tv['red']}/{tv['blue']} | {tf['red']}/{tf['blue']} |")
    for r in rows:
        if r["found"]:
            print(f"\n{r['match_id']} TIP changes (side, count, pts, err_s): {r['tip_changes']}")
            if r["tip_unread"]:
                print(f"{r['match_id']} TIP unread (side, reason, pts): {r['tip_unread']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
