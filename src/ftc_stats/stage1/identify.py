"""Video-first match identity (spec 4.4 IDs; Allen 2026-11-30: the pipeline never blocks on FTCScout).

Per candidate, keyframes of the match window give two votes (read_overlay):
  header : the match header ("Qualification 12 of 36" -> Q012, "Practice 3 of 6" -> P03,
           "Playoff Match 3" -> S03; header.HeaderReader).
  teams  : the 4 team numbers of the score bar (overlay_id.read_bar).
decide() then names every candidate of an event:
  1. header Q/S and FTCScout has that match: its ID if the voted teams equal FTCScout's, or one
     alliance equals and the other is a fragment (id_method header_teams, team_vote_fragment kept);
     only fragments count as unread teams; a time link to another match, or other teams -> manual.
  2. header Q/S/P without an FTCScout match (practice, not synced yet, event not on FTCScout): the
     header ID, suffix 'u' if the event is not on FTCScout (id_method header); voted teams required.
  3. no header text: the time link if there is one (ftcscout_time); else a timestamp ID
     <EVENT>-T<YYYYMMDD-HHMMSS>Z from the file offset, or <EVENT>-T<file stem>-<start s> without one
     (id_method timestamp); voted teams required.
  4. header text in no known form ("Test Match 1", "Example Match") -> manual (not a match).
  5. one ID on several plays: playoff ties in time order if FTCScout has that many matches in the
     series (S06, S06-2); else the earlier plays get suffix 'v' (voided first play; spec 4.4) if their
     voted teams agree and the time link does not confirm an earlier play; else manual.
Nothing is guessed: every name comes from the header, FTCScout or the time, and id_method says which.
"""
from __future__ import annotations

import datetime as dt
from collections import Counter
from pathlib import Path

import numpy as np

from . import verify

VOTE_MIN = 3  # agreeing reads needed for a header or team vote
VOTE_FRAC = 0.8  # of the readable reads
FIRST_E, LAST_E = 2.0, 156.0  # keyframes inside the match (the overlay fades in during the first ~1.5 s)


def vote(values: list) -> tuple[object | None, dict]:
    """Most common non-None value if it has >= VOTE_MIN reads and >= VOTE_FRAC of the non-None reads."""
    vals = [v for v in values if v is not None]
    c = Counter(vals)
    if not c:
        return None, {"reads": len(values), "readable": 0}
    best, n = c.most_common(1)[0]
    ok = n >= VOTE_MIN and n >= VOTE_FRAC * len(vals)
    return (best if ok else None), {"reads": len(values), "readable": len(vals), "top": str(best), "top_n": n,
                                    "others": {str(k): v for k, v in c.items() if k != best}}


def header_vote(reads: list) -> dict:
    """reads: HeaderRead per keyframe. kind 'id' with (kind, number), 'unknown' with the text, or 'none'."""
    known, _ = vote([(r.kind, r.number) if r.kind else None for r in reads])
    if known is not None:
        return {"status": "id", "kind": known[0], "number": known[1]}
    text, st = vote([r.text if (r.text and r.kind is None) else None for r in reads])
    if text is not None:
        return {"status": "unknown", "text": text, **st}
    if any(r.text for r in reads):
        return {"status": "unsure", "texts": sorted({r.text for r in reads if r.text})[:5]}
    return {"status": "none"}


def _fragment_of(read: tuple, want: tuple) -> bool:
    """Each read number equals or is a contiguous piece of the matching wanted number (a digit hidden by
    a logo: 1861 for 18611; AUWAQ r4 2026-11-30). Same rule as verify.alliance_agreement."""
    for w in (want, want[::-1]):
        if all(str(r) == str(x) or (len(str(r)) < len(str(x)) and str(r) in str(x)) for r, x in zip(read, w)):
            return True
    return False


def team_vote(reads: list[dict]) -> tuple[dict | None, dict]:
    """reads: overlay_id.read_bar dicts. Winner = {'red': [..], 'blue': [..]} (sorted ints) or None.
    A read whose numbers are all fragments of the leading read is no evidence either way."""
    keys = [(tuple(sorted(int(x) for x in r["red_teams"])), tuple(sorted(int(x) for x in r["blue_teams"])))
            if r.get("red_teams") and r.get("blue_teams") else None for r in reads]
    lead = Counter(k for k in keys if k is not None).most_common(1)
    if lead:
        top = lead[0][0]
        keys = [None if (k is not None and k != top and _fragment_of(k[0], top[0]) and _fragment_of(k[1], top[1]))
                else k for k in keys]
    w, st = vote(keys)
    st["fragments"] = sum(1 for r in reads if r.get("red_teams") and r.get("blue_teams")) - st["readable"]
    return ({"red": list(w[0]), "blue": list(w[1])} if w else None), st


def read_overlay(rel: str, box: tuple[int, int, int, int], start: float, reader, hreader) -> dict:
    """Header and team reads on the keyframes of [start + FIRST_E, start + LAST_E] of a raw file."""
    from . import header, locate, overlay_id, video

    b = locate.Box(*box)
    y0, y1 = header.header_rows(b.y)
    frames, pts = video.decode(rel, ss=start + FIRST_E, t=LAST_E - FIRST_E, keyframes_only=True,
                               crop=(1280, b.y + b.h - y0, 0, y0))
    bb = locate.Box(b.w, b.h, b.x, b.y - y0)
    hreads = [hreader.read(f[:y1 - y0]) for f in frames]
    treads = [overlay_id.read_bar(f, bb, reader) for f in frames]
    teams, tst = team_vote(treads)
    return {"keyframes": len(frames), "header": header_vote(hreads), "header_texts": [h.text for h in hreads],
            "teams": teams, "team_vote": tst}


def suffix(kind: str, number: int) -> str:
    return f"Q{number:03d}" if kind == "Q" else f"P{number:02d}" if kind == "P" else f"S{number:02d}"


def timestamp_id(event: str, rel: str, raw_start: float, offset: float | None) -> str:
    if offset is not None:
        t = dt.datetime.fromtimestamp(raw_start + offset, dt.timezone.utc)
        return f"{event}-T{t:%Y%m%d-%H%M%S}Z"
    return f"{event}-T{Path(rel).stem}-{int(round(raw_start))}"


def decide(event: str, recs: list[dict], matches: list | None) -> None:
    """Set match_id, id_method, teams, teams_source, ftcscout_linked (or status manual + reason) on
    each full record with an `overlay` read. `matches`: FTCScout matches, None if not on FTCScout."""
    by_id = {f"{event}-{m.match_id_suffix}": m for m in (matches or [])}
    for r in recs:
        ov = r.get("overlay")
        if r.get("coverage") != "full" or ov is None or r.get("status_reason") == "anchor_disagree":
            continue
        h, teams = ov["header"], ov["teams"]
        time_id = r.get("match_id") if r.get("id_method") == "ftcscout_time" else None
        r.pop("status_reason", None)
        r["status"] = "ok"
        if h["status"] == "id":
            hid = f"{event}-{suffix(h['kind'], h['number'])}"
            m = by_id.get(hid)
            if m is not None:
                want = {"red": sorted(m.red), "blue": sorted(m.blue)}
                agree = _teams_agree(teams, want)
                if time_id is not None and time_id != hid:
                    _manual(r, f"header_time_disagree:{hid}|{time_id}")
                elif agree == "conflict":
                    _manual(r, f"header_teams_disagree:{hid}")
                elif agree == "none" and time_id is None:
                    _manual(r, "teams_unread")
                else:
                    _link(r, hid, "header_teams" if agree != "none" else "header_time", want, "ftcscout", m)
                    r["time_link_agrees"] = time_id == hid
                    if agree == "fragment":
                        r["team_vote_fragment"] = teams
                continue
            if teams is None:
                _manual(r, "teams_unread")
                continue
            _set(r, hid + ("u" if matches is None else ""), "header", teams, "overlay_vote", False)
        elif h["status"] == "none":
            if time_id is not None:
                r["ftcscout_linked"] = True
                r["teams_source"] = "ftcscout"
                continue
            if teams is None:
                _manual(r, "teams_unread")
                continue
            off = (r.get("file_offset") or {}).get("offset_s")
            _set(r, timestamp_id(event, r["raw_rel_path"], r["timing"]["raw_start_s"], off), "timestamp", teams,
                 "overlay_vote", False)
        else:
            _manual(r, f"header_{h['status']}:{h.get('text') or h.get('texts')}")
    _voided(recs, event, matches)


def _teams_agree(teams: dict | None, want: dict) -> str:
    """Voted teams vs FTCScout's, per alliance by verify.alliance_agreement: 'exact' (both alliances
    exact), 'fragment' (one exact, the other a fragment), 'none' (unread, or only fragments: no
    evidence either way), 'conflict' (any alliance conflicts). CAONNYQ S05/S07 (r5): the vote read
    blue 858 every time for FTCScout's 35858, while red was exact; 858 is not a team at that event."""
    if teams is None:
        return "none"
    a = [verify.alliance_agreement([str(x) for x in teams[k]], sorted(str(x) for x in want[k])) for k in ("red", "blue")]
    if "conflict" in a or "unreadable" in a:
        return "conflict" if "conflict" in a else "none"
    if a == ["exact", "exact"]:
        return "exact"
    return "fragment" if "exact" in a else "none"


def _set(r: dict, mid: str, method: str, teams: dict, source: str, linked: bool) -> None:
    r.update(match_id=mid, id_method=method, teams=teams, teams_source=source, ftcscout_linked=linked)


def _link(r: dict, mid: str, method: str, teams: dict, source: str, m) -> None:
    _set(r, mid, method, teams, source, True)
    r["ftcscout_auto_points"] = list(m.auto_points) if m.auto_points else None
    r["ftcscout_start_unix"] = m.start_unix


def _manual(r: dict, reason: str) -> None:
    r["status"], r["status_reason"] = "manual", reason
    for k in ("match_id", "id_method", "ftcscout_linked", "teams_source"):
        r.pop(k, None)


def _voided(recs: list[dict], event: str, matches: list | None) -> None:
    """Plays sharing an ID. If FTCScout has as many matches in that playoff series as there are plays
    (ties: S06, S06-2), they are named in time order. Otherwise the earlier plays get 'v' (then 'v2', ...)
    and the last keeps the ID, if their voted teams agree and no earlier play is confirmed by the time
    link. Any other pattern -> manual."""
    groups: dict[str, list[dict]] = {}
    for r in recs:
        if r.get("status") == "ok" and r.get("match_id"):
            groups.setdefault(r["match_id"], []).append(r)
    for mid, rs in groups.items():
        if len(rs) < 2:
            continue
        times = [_abs_time(x) for x in rs]
        if any(np.isnan(times)):
            if len({x["raw_rel_path"] for x in rs}) > 1:
                _all_manual(rs, f"repeated_id_unordered:{mid}")
                continue
            times = [x["timing"]["raw_start_s"] for x in rs]
        rs = [x for _, x in sorted(zip(times, rs), key=lambda z: z[0])]
        seen = {(tuple(x["teams"]["red"]), tuple(x["teams"]["blue"])) for x in rs}
        if len(seen) > 1:
            _all_manual(rs, f"repeated_id_teams_differ:{mid}")
            continue
        series = mid.rsplit("-", 1)[1]
        ties = sorted((m for m in (matches or []) if series.startswith("S") and m.level != "Quals"
                       and m.series == int(series[1:3])), key=lambda m: m.num)
        if len(ties) == len(rs) > 1:
            for x, m in zip(rs, ties):
                _link(x, f"{event}-{m.match_id_suffix}", x["id_method"] + "+series_order", x["teams"], x["teams_source"], m)
            continue
        if any(x.get("time_link_agrees") for x in rs[:-1]):
            _all_manual(rs, f"repeated_id_time_confirms_earlier:{mid}")
            continue
        for k, x in enumerate(rs[:-1]):
            x["match_id"] = mid + ("v" if k == 0 else f"v{k + 1}")
            x["id_method"] += "+voided_earlier_play"
            x["ftcscout_linked"] = False
            x.pop("ftcscout_start_unix", None)
            x.pop("ftcscout_auto_points", None)


def _all_manual(rs: list[dict], reason: str) -> None:
    for x in rs:
        _manual(x, reason)


def _abs_time(r: dict) -> float:
    """Comparable time of a play: unix time if the file offset is known, else NaN."""
    off = (r.get("file_offset") or {}).get("offset_s")
    return r["timing"]["raw_start_s"] + off if off is not None else float("nan")
