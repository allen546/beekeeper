"""I5 event table: one row per team over the event's matches, as CSV and one static HTML page.

Pure functions on `stats_live.match_stats` outputs. Rules:
- Only `status == "final"` matches enter the measures. A live provisional match is counted in `n_provisional` and listed
  apart; it never changes a measure. When a match has both, the final one wins.
- Rates (LEAVE, PARK) carry k, n and a Wilson 95 % interval. Other measures carry n, median and range; the mean with a
  normal-approximation 95 % interval only for n >= 5 (a rough interval: matches are few and not normal).
- The delivered-per-visit value is an estimate (TIP-bounded fill): a range with k visits, never a plain number.
- Output files are written to a temp file in the same folder, then renamed.
"""
from __future__ import annotations

import csv
import html
import io
import math
import os
import statistics
import tempfile
from pathlib import Path

MEASURES = {  # name -> getter on a robot row of match_stats
    "max_speed_p95_in_s": lambda r: r["max_speed"]["p95_in_s"],
    "distance_in": lambda r: r["distance_in"],
    "still_time_s": lambda r: r["still_time_s"],
    "hive_range_time_s": lambda r: r["zone_time_s"]["hive_range"],
    "loading_zone_time_s": lambda r: r["zone_time_s"]["loading_zone"],
    "hive_visits_n": lambda r: r["hive_visits"]["n"],
    "auto_path_in": lambda r: r["auto_path"].get("path_in"),
}
SHARES = ("leave", "auto_park", "teleop_park")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n <= 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)


def summarize(vals: list[float]) -> dict:
    v = [x for x in vals if x is not None]
    if not v:
        return {"n": 0}
    out = {"n": len(v), "median": round(statistics.median(v), 2), "min": round(min(v), 2), "max": round(max(v), 2)}
    if len(v) >= 5:
        m, sd = statistics.mean(v), statistics.stdev(v)
        h = 1.96 * sd / math.sqrt(len(v))
        out.update(mean=round(m, 2), mean_lo=round(m - h, 2), mean_hi=round(m + h, 2))
    return out


def team_rows(ms: dict) -> list[dict]:
    """Flat rows (one per robot) of one match_stats result; every row says its source and status."""
    rows = []
    for tm, r in ms["robots"].items():
        if r.get("status") == "manual":
            rows.append({"team": tm, "match_id": ms["match_id"], "status": ms["status"], "manual": r["reason"], "source": ms["source"]})
            continue
        fill = (r.get("level1") or {}).get("delivered_per_visit")
        rows.append({
            "team": tm, "match_id": ms["match_id"], "status": ms["status"], "alliance": r["alliance"],
            "source": ms["source"], "meta": ms["meta"], "flags": ms["flags"],
            **{k: g(r) for k, g in MEASURES.items()},
            "speed_status": r["max_speed"]["status"],
            **{k: r["leave_park"].get(k) for k in SHARES}, "leave_park_source": r["leave_park"].get("source"),
            "fill": fill,
        })
    return rows


def choose_matches(stats_list: list[dict]) -> tuple[list[dict], list[dict]]:
    """(final, provisional_only). A final match replaces a provisional one with the same id."""
    final = {m["match_id"]: m for m in stats_list if m["status"] == "final"}
    prov = {m["match_id"]: m for m in stats_list if m["status"] != "final" and m["match_id"] not in final}
    return [final[k] for k in sorted(final)], [prov[k] for k in sorted(prov)]


def build_table(stats_list: list[dict]) -> dict:
    final, prov = choose_matches(stats_list)
    teams: dict[str, dict] = {}

    def slot(tm: str) -> dict:
        return teams.setdefault(tm, {"team": tm, "rows": [], "prov_rows": []})

    for ms in final:
        for r in team_rows(ms):
            slot(r["team"])["rows"].append(r)
    for ms in prov:
        for r in team_rows(ms):
            slot(r["team"])["prov_rows"].append(r)
    out = []
    for tm in sorted(teams):
        t = teams[tm]
        rows = [r for r in t["rows"] if "manual" not in r]
        man = [r for r in t["rows"] if "manual" in r]
        e: dict = {"team": tm, "n_final": len(t["rows"]), "n_provisional": len(t["prov_rows"]),
                   "n_manual": len(man), "manual": [f"{r['match_id']}: {r['manual']}" for r in man],
                   "provisional_matches": sorted({r["match_id"] for r in t["prov_rows"]}),
                   "matches": [r["match_id"] for r in t["rows"]]}
        e["measures"] = {k: summarize([r[k] for r in rows]) for k in MEASURES}
        sh = {}
        for k in SHARES:
            vals = [r[k] for r in rows if r.get(k) is not None]
            kk = sum(bool(v) for v in vals)
            sh[k] = {"k": kk, "n": len(vals), "share": round(kk / len(vals), 3) if vals else None, "wilson95": wilson(kk, len(vals)),
                     "n_ftcscout": sum(1 for r in rows if r.get(k) is not None and r["leave_park_source"] == "FTCScout")}
        e["shares"] = sh
        fills = [r["fill"] for r in rows if r.get("fill")]
        kv = sum(f["k_visits"] for f in fills)
        e["delivered_per_visit"] = ({"per_visit_lo": round(sum(f["per_visit_lo"] * f["k_visits"] for f in fills) / kv, 2),
                                     "per_visit_hi": round(sum(f["per_visit_hi"] * f["k_visits"] for f in fills) / kv, 2),
                                     "k_visits": kv, "n_matches": len(fills), "method": "tip_bounded_fill", "status": "estimate"}
                                    if fills else None)
        e["sources"] = [{"match_id": r["match_id"], "source": r["source"], "meta": r["meta"]} for r in rows]
        fl = sorted({f for r in rows for f in r["flags"]} | ({"manual"} if man else set()) | ({"provisional_excluded"} if t["prov_rows"] else set()))
        if any(r["speed_status"] == "floor_not_measured" for r in rows):
            fl.append("speed_floor_not_measured")
        e["flags"] = fl
        out.append(e)
    return {"teams": out, "n_matches_final": len(final), "n_matches_provisional_only": len(prov)}


def _cell(m: dict) -> str:
    return "" if not m.get("n") else f"{m['median']} [{m['min']}-{m['max']}] n={m['n']}"


def to_csv(table: dict) -> str:
    cols = ["team", "n_final", "n_provisional", "n_manual"]
    for k in MEASURES:
        cols += [f"{k}_n", f"{k}_median", f"{k}_min", f"{k}_max", f"{k}_mean", f"{k}_mean_lo", f"{k}_mean_hi"]
    for k in SHARES:
        cols += [f"{k}_k", f"{k}_n", f"{k}_wilson_lo", f"{k}_wilson_hi", f"{k}_n_ftcscout"]
    cols += ["delivered_per_visit_lo", "delivered_per_visit_hi", "delivered_k_visits", "delivered_status", "flags", "sources"]
    buf = io.StringIO()
    w = csv.DictWriter(buf, cols)
    w.writeheader()
    for t in table["teams"]:
        r = {"team": t["team"], "n_final": t["n_final"], "n_provisional": t["n_provisional"], "n_manual": t["n_manual"]}
        for k, m in t["measures"].items():
            r.update({f"{k}_n": m["n"], **{f"{k}_{s}": m.get(s) for s in ("median", "min", "max", "mean", "mean_lo", "mean_hi")}})
        for k, s in t["shares"].items():
            w_ = s["wilson95"] or (None, None)
            r.update({f"{k}_k": s["k"], f"{k}_n": s["n"], f"{k}_wilson_lo": w_[0], f"{k}_wilson_hi": w_[1], f"{k}_n_ftcscout": s["n_ftcscout"]})
        d = t["delivered_per_visit"]
        if d:
            r.update(delivered_per_visit_lo=d["per_visit_lo"], delivered_per_visit_hi=d["per_visit_hi"], delivered_k_visits=d["k_visits"], delivered_status="estimate")
        r["flags"] = "; ".join(t["flags"])
        r["sources"] = " | ".join(f"{s['match_id']}: {s['source']['tracks']} tracks, TIP {s['source']['tip']}, LEAVE/PARK {s['source']['leave_park']}" for s in t["sources"])
        w.writerow(r)
    return buf.getvalue()


def to_html(table: dict, title: str = "Event table") -> str:
    e = html.escape
    head = ["Team", "Final n", "Prov. n", "Max speed p95 (in/s)", "Distance (in)", "Still (s)", "HIVE visits", "LEAVE k/n (Wilson 95)",
            "AUTO PARK k/n", "TELEOP PARK k/n", "Delivered per visit (ESTIMATE)", "Flags", "Sources"]
    rows = []
    for t in table["teams"]:
        m = t["measures"]
        sh = lambda k: "" if not t["shares"][k]["n"] else f"{t['shares'][k]['k']}/{t['shares'][k]['n']} {t['shares'][k]['wilson95']}"
        d = t["delivered_per_visit"]
        dv = f"{d['per_visit_lo']}-{d['per_visit_hi']} (k={d['k_visits']} visits, {d['n_matches']} matches, {d['method']})" if d else "none"
        src = "; ".join(f"{s['match_id']}: {s['source']['tracks']}/{s['source']['tip']}/{s['source']['leave_park']}, {s['meta'].get('view') or '?'} {s['meta'].get('resolution') or '?'} {s['meta'].get('track_hz')} Hz" for s in t["sources"])
        cells = [t["team"], t["n_final"], t["n_provisional"], _cell(m["max_speed_p95_in_s"]), _cell(m["distance_in"]), _cell(m["still_time_s"]),
                 _cell(m["hive_visits_n"]), sh("leave"), sh("auto_park"), sh("teleop_park"), dv, "; ".join(t["flags"] + t["manual"]), src]
        rows.append("<tr>" + "".join(f"<td>{e(str(c))}</td>" for c in cells) + "</tr>")
    return ("<!doctype html><meta charset=utf-8><title>" + e(title) + "</title><style>body{font:14px sans-serif}table{border-collapse:collapse}"
            "td,th{border:1px solid #999;padding:3px 6px;vertical-align:top}th{background:#eee}</style><h1>" + e(title) + "</h1>"
            f"<p>{table['n_matches_final']} final matches in the measures; {table['n_matches_provisional_only']} provisional-only matches are excluded. "
            "Cells: median [min-max] n. Delivered per visit is an estimate, not a count.</p><table><tr>"
            + "".join(f"<th>{e(h)}</th>" for h in head) + "</tr>" + "".join(rows) + "</table>")


def _atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def write_event_table(stats_list: list[dict], out_dir: str | Path, title: str = "Event table") -> dict:
    d = Path(out_dir)
    table = build_table(stats_list)
    _atomic(d / "event_table.csv", to_csv(table))
    _atomic(d / "event_table.html", to_html(table, title))
    return table
