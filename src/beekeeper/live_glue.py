"""I7 glue (pure logic, no models): segment clock and chain, overlay events -> scheduler events / tracker / stats,
registration choice, atomic files and the run record.

Shared definitions: the scheduler's `MatchEvent` and stats_live's `TipChange` are the only event types; the overlay
reader's dicts are converted here and nowhere else.

Time bases (all stated, none hidden):
- `pts` of a frame is its file PTS. A match that spans 2 segments uses a CHAIN: global pts = local pts + offset of the
  segment. offset(seg2) = last global pts seen in seg1 + 1/12.5 s - first pts seen in seg2 (error at most one selected
  frame step, 0.1 s). Segments are not contiguous after a restart or a gap: the chain starts again then.
- `wall` (for the scheduler) = segment start wall + (pts - video start of the file). Segment start wall = manifest
  `start_utc` when the segment is closed, else the previous segment's start + its duration, else the session prefix
  HHMMSS (Beijing time in the folder name) + index * segment length. Accuracy about 1 to 2 s; it only orders events.
"""
from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from beekeeper.live_reg import corner_error
from beekeeper.scheduler import MatchEvent
from beekeeper.stats_live import TipChange

BEIJING = timezone(timedelta(hours=8))
STEP_S = 1 / 12.5
CORNER_THRESHOLD_IN = 2.0  # first value (Allen, 2026-12-08); not tuned
SEG_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})/([^/]+)/(\d{6})_(\d{3})\.ts$")


# ---- files
def write_atomic(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def write_json_atomic(path: Path, obj) -> None:
    write_atomic(path, json.dumps(obj))


def append_jsonl(path: Path, rec: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


# ---- segments
def parse_seg(rel: str) -> dict | None:
    m = SEG_RE.match(rel)
    return {"date": m[1], "room": m[2], "prefix": m[3], "idx": int(m[4])} if m else None


def room_of(rel: str) -> str | None:
    p = parse_seg(rel)
    return p["room"] if p else None


def ffprobe_video(path: Path) -> dict:
    """{"start": video start_time s, "duration": format duration s or None}. Raises on a file ffprobe cannot read."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=start_time:format=duration",
                        "-of", "json", str(path)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {r.stderr[-200:]}")
    j = json.loads(r.stdout)
    st = j["streams"][0].get("start_time") if j.get("streams") else None
    if st is None:
        raise RuntimeError(f"{path}: no video stream start_time")
    d = j.get("format", {}).get("duration")
    return {"start": float(st), "duration": float(d) if d else None}


class SegClock:
    """Wall time of a (segment, pts). `entries()` returns {path: /segments entry}; `vstart(path)` the video start of a file."""

    def __init__(self, entries: Callable[[], dict], vstart: Callable[[str], float], seg_len_s: float = 1800.0):
        self.entries, self.vstart, self.seg_len_s = entries, vstart, seg_len_s

    def base(self, rel: str) -> float:
        ents = self.entries()
        man = (ents.get(rel) or {}).get("manifest")
        if man and man.get("start_utc"):
            return datetime.fromisoformat(man["start_utc"]).timestamp()
        p = parse_seg(rel)
        if p is None:
            raise ValueError(f"segment path {rel!r} does not match DATE/ROOM/HHMMSS_NNN.ts")
        if p["idx"] > 0:
            prev = f"{p['date']}/{p['room']}/{p['prefix']}_{p['idx'] - 1:03d}.ts"
            pm = (ents.get(prev) or {}).get("manifest")
            if pm and pm.get("start_utc") and pm.get("duration_s"):
                return datetime.fromisoformat(pm["start_utc"]).timestamp() + float(pm["duration_s"])
        t = datetime.strptime(p["date"] + p["prefix"], "%Y-%m-%d%H%M%S").replace(tzinfo=BEIJING).timestamp()
        return t + p["idx"] * self.seg_len_s

    def wall(self, rel: str, pts: float) -> float:
        return self.base(rel) + pts - self.vstart(rel)


class Chain:
    """Global pts across consecutive segments of one room (see the module docstring). `note(seg, pts)` per frame."""

    def __init__(self) -> None:
        self.segs: list[dict] = []   # {"seg", "offset", "first", "last"} (local pts first/last)

    def note(self, seg: str, pts: float) -> float:
        """Register a frame; return its global pts."""
        if not self.segs:
            self.segs.append({"seg": seg, "offset": 0.0, "first": pts, "last": pts})
        elif self.segs[-1]["seg"] != seg:
            prev = self.segs[-1]
            glast = prev["last"] + prev["offset"]
            self.segs.append({"seg": seg, "offset": glast + STEP_S - pts, "first": pts, "last": pts})
        s = self.segs[-1]
        s["last"] = max(s["last"], pts)
        return pts + s["offset"]

    def reset(self) -> None:
        self.segs = []

    def to_local(self, gpts: float) -> tuple[str, float]:
        for s in reversed(self.segs):
            if gpts >= s["first"] + s["offset"] - STEP_S:
                return s["seg"], gpts - s["offset"]
        s = self.segs[0]
        return s["seg"], gpts - s["offset"]

    def table(self) -> list[dict]:
        return [dict(s) for s in self.segs]


# ---- overlay events -> scheduler, tracker, stats
@dataclass
class MatchRecord:
    mid: str
    start: dict                                  # {"segment","pts" local,"gpts","err_s","method","wall"}
    end: dict | None = None
    identity: dict | None = None                 # {"status","label","teams","reason"}
    tips: list = field(default_factory=list)     # tip events: {"side","count","match_t","err_s"}
    summary: dict | None = None
    status: str = "open"                         # open | ended | closed | manual
    reason: str | None = None
    updates: list = field(default_factory=list)

    def asdict(self) -> dict:
        return dict(self.__dict__)


class MatchBook:
    """Overlay events in, actions out. `to_local(gpts) -> (segment, local pts)`, `wall_of(segment, local pts)`.

    Actions: ("sched", MatchEvent) | ("start", rec) | ("update", rec) | ("identity", rec) | ("tip", rec, TipChange) |
    ("end", rec) | ("summary", rec) | ("abort", rec). One match at a time (the overlay reader finishes a match before the next).
    """

    def __init__(self, to_local: Callable, wall_of: Callable, source: str = "live"):
        self.to_local, self.wall_of, self.source = to_local, wall_of, source
        self.cur: MatchRecord | None = None
        self.done: list[MatchRecord] = []

    def _ev(self, kind: str, gpts: float) -> MatchEvent:
        seg, lp = self.to_local(gpts)
        return MatchEvent(kind, seg, lp, self.wall_of(seg, lp), self.source)

    def feed(self, e: dict) -> list[tuple]:
        t, out = e["type"], []
        if t == "match_start":
            ev = self._ev("match_start", e["pts"])
            self.cur = MatchRecord(f"m{int(ev.wall)}", {"segment": ev.segment, "pts": ev.pts, "gpts": e["pts"], "err_s": e["err_s"],
                                                       "method": e["method"], "wall": ev.wall})
            out += [("sched", ev), ("start", self.cur)]
        elif self.cur is None:
            return out
        elif t == "match_start_update":
            self.cur.updates.append({"gpts": e["pts"], "err_s": e["err_s"], "method": e["method"]})
            out.append(("update", self.cur))
        elif t == "identity":
            ok = e["status"] == "ok"
            self.cur.identity = {"status": e["status"], "label": e["header"].get("label") if ok else None,
                                 "teams": {k: [str(x) for x in e["teams"][k]] for k in ("red", "blue")} if ok else None,
                                 "reason": None if ok else {"header": e["header"].get("reason"), "teams": e["teams"].get("reason")}}
            out.append(("identity", self.cur))
        elif t == "tip":
            tc = TipChange(e["side"], int(e["count"]), e["pts"] - self.cur.start["gpts"], "overlay")
            self.cur.tips.append({"side": e["side"], "count": e["count"], "match_t": tc.match_t, "err_s": e.get("err_s")})
            out.append(("tip", self.cur, tc))
        elif t == "match_end":
            ev = self._ev("match_end", e["pts"])
            self.cur.end = {"segment": ev.segment, "pts": ev.pts, "gpts": e["pts"], "wall": ev.wall, "status": e.get("status"),
                            "reason": e.get("reason")}
            self.cur.status = "ended"
            out += [("sched", ev), ("end", self.cur)]
        elif t == "match_summary":
            self.cur.summary = {k: e.get(k) for k in ("tips", "tip_changes", "start_pts", "start_err_s", "start_method", "end_pts", "start_conflict")}
            self.cur.status = "closed" if self.cur.end else "manual"
            self.cur.reason = None if self.cur.end else "summary without match_end"
            out.append(("summary", self.cur))
            self.done.append(self.cur)
            self.cur = None
        elif t == "match_abort":
            self.cur.status, self.cur.reason = "manual", f"match_abort: {e.get('reason')}"
            out.append(("abort", self.cur))
            self.done.append(self.cur)
            self.cur = None
        return out


def match_label(event: str, rec: dict) -> tuple[str, str]:
    """(match id, identity status). An unread header gives a timestamp id and status manual, never a guess."""
    idn = rec.get("identity") or {}
    if idn.get("status") == "ok" and idn.get("label"):
        return f"{event}-{idn['label']}", "ok"
    return f"{event}-{rec['mid']}", "manual"


# ---- registration
def compare_registration(last_reg: dict, plate_reg: dict, threshold_in: float = CORNER_THRESHOLD_IN) -> dict:
    """Last good vs the live plate. action: keep_last_good | switch_to_plate | plate_unavailable (flag, last good kept)."""
    if plate_reg.get("status") != "ok" or plate_reg.get("H") is None:
        return {"action": "plate_unavailable", "reason": f"live plate registration not ok: {plate_reg.get('reason')}",
                "threshold_in": threshold_in}
    ce = corner_error(last_reg["H"], plate_reg["H"])
    act = "switch_to_plate" if ce["corner_in_max"] > threshold_in else "keep_last_good"
    return {"action": act, "corner_in_max": ce["corner_in_max"], "corner_in": ce["corner_in"], "centre_in": ce["centre_in"],
            "threshold_in": threshold_in}


class RegStore:
    """Last good registration per (room, view): the final `field.json` of the previous match, kept on disk."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)

    def _f(self, room: str, view: str) -> Path:
        return self.folder / f"last_reg_{room}_{view}.json"

    def get(self, room: str, view: str) -> dict | None:
        try:
            return json.loads(self._f(room, view).read_text())
        except (OSError, ValueError):
            return None

    def put(self, room: str, view: str, field_json: Path, match_id: str) -> bool:
        reg = json.loads(Path(field_json).read_text())
        if reg.get("status") != "ok" or reg.get("H") is None:
            return False
        reg["from_match"] = match_id
        write_json_atomic(self._f(room, view), reg)
        return True


# ---- run record
def git_commit(repo: Path) -> str:
    r = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    return (r.stdout.strip() or "unknown") + ("+dirty" if dirty else "")


def run_record(repo: Path, params: dict, extra: dict | None = None) -> dict:
    return {"git_commit": git_commit(repo), "command": " ".join(sys.argv), "params": params, "host": platform.node(),
            "python": platform.python_version(), "started": time.time(), "started_iso": datetime.now(timezone.utc).isoformat(),
            **(extra or {})}
