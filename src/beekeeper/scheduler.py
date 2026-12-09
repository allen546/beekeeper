"""Scheduler and catch-up (architecture I6): the inference end's work planner. Pure logic, standard library, no models, no video.

It decides what runs next and keeps state in an append-only JSON-lines journal. The caller passes in plain data:
mirror state per segment (`SegInfo`; `load_mirror_states` reads the files that mirror.py writes), match events
(`MatchEvent`) and the live worker position (`LivePos`). `MatchEvent` is defined HERE because the live overlay reader
(overlay_live.py) is not finished; align the two when it lands. The caller computes `wall` (segment start + pts).

Rules (all numbers are parameters in `Params`; first proposals, not measured unless stated):
- Live: if now - LivePos.wall > lag_limit_s (5 s) the planner orders `skip_to_live` and journals a `gap`
  (segment, pts from/to, reason). Pts "to" is the mirror's held end of that segment.
- Backlog runs only while no match is on the clock (match_start seen, no match_end). A match_start preempts the
  running backlog job; the job goes back to the backlog (no done marker).
- Order: (1) final passes, oldest ended match first; (2) scan jobs (overlay reader over spans no live worker read:
  held mirror pts minus live coverage minus other scans, and the spans of `gap`s); (3) segments still being fetched:
  wait. A match over a segment boundary waits until both parts are held; other jobs go on.
- Fit: expected next start = last match start + period (median of observed start gaps, else period_s). A job is not
  started if now + estimate > expected start - margin_s, unless pending jobs > backlog_limit. If the expected start
  is more than grace_s in the past it is unknown and the job runs. Estimates: final_est_s = 120 s (lab timings);
  scan_est_per_s = 0.05 s per s of video is NOT measured.
- A job is done only when out_root/<job id>/DONE exists (the runner writes it last). Scan jobs write events.jsonl
  (one MatchEvent per line) before DONE; the planner reads it. On restart: journal replay; every open match becomes
  an orphan (its end is found by a scan); jobs without DONE go back to the backlog.
- No guessing: when it cannot decide (segment state manual, end without start, DONE missing) it journals `manual`.
"""
from __future__ import annotations

import json
import os
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class MatchEvent:
    kind: str          # "match_start" | "match_end"
    segment: str
    pts: float
    wall: float
    source: str = "live"   # "live" | "scan"


@dataclass(frozen=True)
class LivePos:
    segment: str
    pts: float
    wall: float        # wall time of the newest processed frame


@dataclass(frozen=True)
class SegInfo:
    path: str
    held_pts: float                  # seconds of video held by the mirror
    state: str = "partial"           # mirror state file: partial | complete | manual
    duration: float | None = None    # known when the receiver closed the segment
    reason: str | None = None


def load_mirror_states(mirror: Path, meta) -> dict[str, SegInfo]:
    """Read MIRROR/**/*.state.json ({"state","reason","held"} bytes). meta(path, held_bytes) -> (held_pts, duration)."""
    out = {}
    for f in sorted(Path(mirror).rglob("*.state.json")):
        rel = str(f.relative_to(mirror))[: -len(".state.json")]
        st = json.loads(f.read_text())
        pts, dur = meta(rel, st.get("held", 0))
        out[rel] = SegInfo(rel, pts, st["state"], dur, st.get("reason"))
    return out


@dataclass
class Params:
    lag_limit_s: float = 5.0
    skip_cooldown_s: float = 3.0
    pre_s: float = 10.0
    post_s: float = 10.0
    final_est_s: float = 120.0
    scan_est_per_s: float = 0.05
    period_s: float = 420.0
    grace_s: float = 60.0
    margin_s: float = 10.0
    backlog_limit: int = 4
    max_match_s: float = 600.0
    min_span_s: float = 5.0
    scan_chunk_s: float = 900.0
    contig_s: float = 3.0
    cover_flush_s: float = 30.0
    dedupe_s: float = 10.0


@dataclass
class Match:
    id: str
    start: MatchEvent
    end: MatchEvent | None = None
    orphan: bool = False


@dataclass
class Job:
    id: str
    kind: str                       # "final" | "scan"
    parts: list                     # [segment, pts_from, pts_to or None = segment end]
    match: str | None = None
    reason: str = ""


@dataclass
class Decision:
    job: Job | None
    why: str
    waiting: list = field(default_factory=list)


def _merge(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _subtract(span, iv):
    a, b = span
    out = []
    for x, y in _merge(iv):
        if y <= a or x >= b:
            continue
        if x > a:
            out.append((a, x))
        a = max(a, y)
    if a < b:
        out.append((a, b))
    return out


class Scheduler:
    def __init__(self, journal: Path, out_root: Path, params: Params | None = None):
        self.journal, self.out_root, self.p = Path(journal), Path(out_root), params or Params()
        self.matches: dict[str, Match] = {}
        self.jobs: dict[str, Job] = {}
        self.dead: set[str] = set()
        self.manual: dict[str, str] = {}
        self.gaps: list[dict] = []
        self.cov: dict[str, list] = {}       # segment -> [[a, b]] read by a live worker
        self.running: str | None = None
        self.torn = 0
        self._open: list | None = None       # [segment, a, b] live interval not yet journaled
        self._last_skip = -1e9
        self._rebuild()

    # ---- journal
    def _j(self, rec: dict):
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        with open(self.journal, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def _rebuild(self):
        lines = self.journal.read_text(encoding="utf-8").splitlines() if self.journal.exists() else []
        for i, ln in enumerate(lines):
            try:
                r = json.loads(ln)
            except ValueError:
                if i == len(lines) - 1:
                    self.torn += 1          # a torn last line is a crash during a write: the record is lost
                    continue
                raise
            k = r["rec"]
            if k == "event":
                self._apply(MatchEvent(**r["ev"]))
            elif k == "cover":
                self.cov.setdefault(r["seg"], []).append([r["a"], r["b"]])
            elif k == "gap":
                self.gaps.append(r)
            elif k == "job":
                self.jobs[r["job"]["id"]] = Job(**r["job"])
            elif k == "manual":
                self.manual[r["key"]] = r["reason"]
                if r.get("job"):
                    self.dead.add(r["job"])
        for m in self.matches.values():
            if m.end is None:
                m.orphan = True
        for j in list(self.jobs.values()):
            if j.kind == "scan" and self._done(j):
                self._ingest(j, journal=False)
        self._plan_finals()

    # ---- helpers
    def out_dir(self, job: Job | str) -> Path:
        return self.out_root / (job if isinstance(job, str) else job.id)

    def _done(self, job: Job) -> bool:
        return (self.out_dir(job) / "DONE").exists()

    def _pending(self, kind: str) -> list[Job]:
        js = [j for j in self.jobs.values() if j.kind == kind and j.id not in self.dead and not self._done(j)]
        return sorted(js, key=lambda j: (j.parts[0][0], j.parts[0][1]))

    def _manual(self, key, reason, job=None):
        if key in self.manual:
            return
        self.manual[key] = reason
        if job:
            self.dead.add(job)
        self._j({"rec": "manual", "key": key, "reason": reason, "job": job})

    def mark_manual(self, key: str, reason: str, job: str | None = None) -> None:
        """Public: a runner or the caller cannot decide; journal status manual (a job named here is not run again)."""
        self._manual(key, reason, job)

    def stream_ended(self, reason: str) -> list[str]:
        """The stream (all segments) ended with a match still open: it has no end. Journal each as manual and make it an
        orphan, so the backlog may run (a scan can still find its end if the end is in the mirror)."""
        ids = []
        for m in self.matches.values():
            if m.end is None and not m.orphan:
                m.orphan = True
                self._manual(f"open:{m.id}", f"{reason}: match {m.id} started at {m.start.segment} pts {m.start.pts:.1f} has no end")
                ids.append(m.id)
        return ids

    def on_clock(self) -> bool:
        return any(m.end is None and not m.orphan for m in self.matches.values())

    # ---- events
    def _apply(self, ev: MatchEvent) -> str | None:
        ms, p = self.matches, self.p
        if ev.kind == "match_start":
            if any(abs(m.start.wall - ev.wall) <= p.dedupe_s for m in ms.values()):
                return None
            for m in ms.values():
                if m.end is None:
                    m.orphan = True
            mid = f"m{int(ev.wall)}"
            ms[mid] = Match(mid, ev)
            return None
        cand = [m for m in ms.values() if m.end is None and 0 < ev.wall - m.start.wall <= p.max_match_s]
        if cand:
            m = max(cand, key=lambda m: m.start.wall)
            m.end, m.orphan = ev, False
            return None
        if any(m.end and abs(m.end.wall - ev.wall) <= p.dedupe_s for m in ms.values()):
            return None
        return f"match_end at {ev.segment} pts {ev.pts:.1f} has no match_start"

    def on_event(self, ev: MatchEvent) -> str | None:
        """Journal and apply one event. Returns the id of a backlog job preempted by a match_start, else None."""
        if ev.kind not in ("match_start", "match_end"):
            raise ValueError(f"unknown event kind {ev.kind!r}")
        self._j({"rec": "event", "ev": asdict(ev)})
        bad = self._apply(ev)
        if bad:
            self._manual(f"end:{ev.segment}:{ev.pts:.1f}", bad)
        self._plan_finals()
        if ev.kind == "match_start" and self.running:
            jid, self.running = self.running, None
            self._j({"rec": "preempted", "job": jid, "wall": ev.wall})
            return jid
        return None

    def _plan_finals(self):
        p = self.p
        for m in self.matches.values():
            jid = "final_" + m.id
            if m.end is None or jid in self.jobs:
                continue
            s, e = m.start, m.end
            if s.segment == e.segment:
                parts = [[s.segment, max(0.0, s.pts - p.pre_s), e.pts + p.post_s]]
            else:
                parts = [[s.segment, max(0.0, s.pts - p.pre_s), None], [e.segment, 0.0, e.pts + p.post_s]]
            self._add_job(Job(jid, "final", parts, m.id, "match ended"))

    def _add_job(self, job: Job):
        self.jobs[job.id] = job
        self._j({"rec": "job", "job": asdict(job)})

    # ---- live
    def _cover(self, seg, a, b):
        if b > a:
            self.cov.setdefault(seg, []).append([a, b])
            self._j({"rec": "cover", "seg": seg, "a": a, "b": b})

    def flush(self):
        if self._open:
            self._cover(*self._open)
            self._open = None

    def on_live(self, pos: LivePos, now: float, segs: dict[str, SegInfo]) -> str | None:
        """Track coverage; return "skip_to_live" when the lag limit is exceeded (and journal the gap)."""
        p, o = self.p, self._open
        if o and o[0] == pos.segment and 0 <= pos.pts - o[2] <= p.contig_s:
            o[2] = pos.pts
            if o[2] - o[1] >= p.cover_flush_s:
                self._cover(*o)
                o[1] = o[2]
        else:
            self.flush()
            self._open = [pos.segment, pos.pts, pos.pts]
        lag = now - pos.wall
        if lag <= p.lag_limit_s or now - self._last_skip < p.skip_cooldown_s:
            return None
        self._last_skip = now
        s = segs.get(pos.segment)
        edge = s.held_pts if s else pos.pts
        g = {"rec": "gap", "segment": pos.segment, "from": pos.pts, "to": edge, "t": now,
             "reason": f"lag {lag:.1f} s > limit {p.lag_limit_s:g} s, skip_to_live"}
        self.gaps.append(g)
        self._j(g)
        self.flush()
        return "skip_to_live"

    # ---- backlog
    def _covered(self, seg: str) -> list:
        iv = list(self.cov.get(seg, []))
        if self._open and self._open[0] == seg:
            iv.append(self._open[1:])
        for j in self.jobs.values():
            if j.kind == "scan" and j.id not in self.dead:
                iv += [[a, b] for s, a, b in j.parts if s == seg]
        return iv

    def _plan_scans(self, segs, live: LivePos | None):
        p = self.p
        for path, s in sorted(segs.items()):
            if s.state == "manual":
                self._manual("seg:" + path, f"mirror state manual: {s.reason}")
                continue
            hi = s.held_pts
            if live and live.segment == path:
                hi = min(hi, live.pts)
            elif s.state != "complete":
                continue                         # still being fetched: wait
            for a, b in _subtract((0.0, hi), self._covered(path)):
                while b - a >= p.min_span_s:
                    c = min(b, a + p.scan_chunk_s)
                    why = "gap" if any(g["segment"] == path and g["from"] < c and g["to"] > a for g in self.gaps) \
                        else "no live worker read this span"
                    self._add_job(Job(f"scan_{path.replace('/', '_')}_{a:.0f}_{c:.0f}", "scan",
                                      [[path, a, c]], None, why))
                    a = c

    def _resolve(self, job: Job, segs):
        """-> (parts, None) when ready, (None, reason) when it must wait; raises KeyError never: manual is journaled."""
        out = []
        for seg, a, b in job.parts:
            s = segs.get(seg)
            if s is None:
                return None, f"{seg} not in the mirror yet"
            if s.state == "manual":
                self._manual("job:" + job.id, f"segment {seg} is manual: {s.reason}", job.id)
                return None, "manual"
            if b is None:
                if s.state != "complete" or s.duration is None:
                    return None, f"{seg} not complete (match spans a segment boundary)"
                b = s.duration
            if s.duration is not None:
                b = min(b, s.duration)
            if s.state != "complete" and s.held_pts < b:
                return None, f"{seg} holds {s.held_pts:.0f} s, needs {b:.0f} s"
            out.append([seg, a, b])
        return out, None

    def expected_next_start(self, now: float) -> float | None:
        w = sorted(m.start.wall for m in self.matches.values())
        if not w:
            return None
        period = statistics.median(b - a for a, b in zip(w, w[1:])) if len(w) > 1 else self.p.period_s
        nxt = w[-1] + period
        return None if nxt < now - self.p.grace_s else nxt

    def estimate(self, job: Job, parts) -> float:
        if job.kind == "final":
            return self.p.final_est_s
        return self.p.scan_est_per_s * sum(b - a for _, a, b in parts)

    def next_job(self, now: float, segs: dict[str, SegInfo], live: LivePos | None = None) -> Decision:
        if self.on_clock():
            return Decision(None, "match on the clock")
        if self.running:
            return Decision(None, f"{self.running} is running")
        self._plan_scans(segs, live)
        pend = self._pending("final") + self._pending("scan")
        nxt, waiting = self.expected_next_start(now), []
        for j in pend:
            parts, why = self._resolve(j, segs)
            if parts is None:
                if why != "manual":
                    waiting.append(f"{j.id}: {why}")
                continue
            if nxt is not None and now + self.estimate(j, parts) > nxt - self.p.margin_s \
                    and len(pend) <= self.p.backlog_limit:
                waiting.append(f"{j.id}: would run into the next match start (expected {nxt:.0f})")
                continue
            return Decision(Job(j.id, j.kind, parts, j.match, j.reason), "next in backlog", waiting)
        return Decision(None, "backlog empty" if not pend else "nothing ready", waiting)

    def start(self, job: Job, now: float):
        if self.on_clock():
            raise RuntimeError(f"refusing to start {job.id}: a match is on the clock")
        self.running = job.id
        self._j({"rec": "job_start", "job": job.id, "t": now})

    def finish(self, job_id: str, now: float) -> bool:
        """Call after the runner wrote DONE. Without the marker the job is not done: journal manual."""
        job, self.running = self.jobs[job_id], None
        if not self._done(job):
            self._manual("job:" + job_id, "runner reported finish but DONE is missing", job_id)
            return False
        if job.kind == "scan":
            self._ingest(job, journal=True)
        self._j({"rec": "job_done", "job": job_id, "t": now})
        return True

    def _ingest(self, job: Job, journal: bool):
        f = self.out_dir(job) / "events.jsonl"
        if not f.exists():
            return
        for ln in f.read_text().splitlines():
            ev = MatchEvent(**{**json.loads(ln), "source": "scan"})
            if journal:
                self.on_event(ev)
            elif (bad := self._apply(ev)):
                self._manual(f"end:{ev.segment}:{ev.pts:.1f}", bad)
        self._plan_finals()
