"""Read one match from the lab FTCScout cache (data/ftcscout_cache/2026/<EVENT>.json) and compare with tracks.

Pure functions on data. FTCScout wins for LEAVE and PARK; a disagreement is reported, never hidden.

Station mapping (ASSUMPTION, checked on the golden match in tests): the score field `autoLeave1`,
`autoParkPoints1`, `dcParkPoints1` belong to the team with `station == "One"` of that alliance, `...2` to "Two".
A value above 0 points means yes. FTCScout gives no TIP times, only counts: `autoHiveTips`, `dcHiveTips`.
"""
from __future__ import annotations

import json
from pathlib import Path

STATION_N = {"One": 1, "Two": 2}


def find_match(event_json: dict | Path | str, match_num: int, level: str = "Quals") -> dict:
    d = event_json if isinstance(event_json, dict) else json.loads(Path(event_json).read_text())
    ms = d["data"]["eventByCode"]["matches"]
    hit = [m for m in ms if m["matchNum"] == match_num and m["tournamentLevel"] == level]
    if len(hit) != 1:
        raise KeyError(f"{len(hit)} matches with matchNum={match_num} level={level}")
    return hit[0]


def per_station(match: dict) -> dict[str, dict]:
    """team -> {alliance, leave, auto_park, teleop_park, source}. A scoreless match gives an empty dict."""
    sc = match.get("scores")
    if not sc:
        return {}
    out: dict[str, dict] = {}
    for t in match["teams"]:
        al = t["alliance"].lower()
        n = STATION_N[t["station"]]
        s = sc[al]
        out[str(t["teamNumber"])] = {
            "alliance": al,
            "leave": s[f"autoLeave{n}"] > 0,
            "auto_park": s[f"autoParkPoints{n}"] > 0,
            "teleop_park": s[f"dcParkPoints{n}"] > 0,
            "no_show": bool(t["noShow"]),
            "source": "FTCScout",
        }
    return out


def tip_counts(match: dict) -> dict[str, dict]:
    """alliance -> {auto, teleop, total} TIP counts from FTCScout (no times)."""
    sc = match.get("scores")
    if not sc:
        return {}
    return {al: {"auto": sc[al]["autoHiveTips"], "teleop": sc[al]["dcHiveTips"], "total": sc[al]["tips"]} for al in ("red", "blue")}


def compare_leave_park(tracks_lp: dict[str, dict], truth: dict[str, dict]) -> list[dict]:
    """One row per robot and measure: value from FTCScout, tracks value kept, verdict agree/disagree/tracks_manual."""
    rows = []
    for tm in sorted(set(tracks_lp) | set(truth)):
        for k in ("leave", "auto_park", "teleop_park"):
            tv = tracks_lp.get(tm, {}).get(k)
            fv = truth.get(tm, {}).get(k)
            if fv is None:
                verdict = "no_ftcscout"
            elif tv is None:
                verdict = "tracks_manual"
            else:
                verdict = "agree" if bool(tv) == bool(fv) else "disagree"
            rows.append({"team": tm, "measure": k, "tracks": tv, "ftcscout": fv, "verdict": verdict,
                         "value": fv if fv is not None else tv,
                         "value_source": "FTCScout" if fv is not None else "tracks"})
    return rows
