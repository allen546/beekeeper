"""Tests for beekeeper.scheduler (I6): unit tests plus a simulated event day with invariant checks and fault cases."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from beekeeper import scheduler as S
from beekeeper.scheduler import LivePos, MatchEvent, Params, Scheduler, SegInfo

SEGS = {"d/r/000000_000.ts": (0.0, 1800.0), "d/r/003000_001.ts": (1800.0, 3600.0), "d/r/060000_002.ts": (3600.0, 5400.0)}
STARTS = [400 + 420 * i for i in range(6)]       # match 3 (index 3) spans the segment boundary at 1800
MATCH_S = 158.0
OUTAGE = (810.0, 990.0)                           # 3 minutes, covers match index 1 (820..978)


def seg_of(wall):
    return next(p for p, (a, b) in SEGS.items() if a <= wall < b)


def ev(kind, wall, source="live"):
    p = seg_of(wall)
    return MatchEvent(kind, p, wall - SEGS[p][0], wall, source)


TRUTH = [ev(k, w) for s in STARTS for k, w in (("match_start", s), ("match_end", s + MATCH_S))]


def pi_segs(t, frozen_at=None):
    """Mirror view at time t. frozen_at: the mirror link is down, bytes held stop at that time."""
    h = t if frozen_at is None else frozen_at
    out = {}
    for p, (a, b) in SEGS.items():
        if h < a:
            continue
        done = h >= b + 2                         # 2 s for the SHA check after close
        out[p] = SegInfo(p, min(h, b) - a, "complete" if done else "partial", (b - a) if h >= b else None)
    return out


def run_day(work: Path, restart_at=None, lag_at=1500.0, end=3400.0, outage=OUTAGE, sched_cls=Scheduler,
            fresh_journal_on_restart=False, params=None):
    """1 s steps. Returns a log dict. A job runs for its estimate; the runner writes events.jsonl then DONE."""
    jr, out = work / "journal.jsonl", work / "out"
    sch = sched_cls(jr, out, params or Params())
    log = {"starts": [], "dones": [], "preempts": [], "orders": [], "sch": sch, "restarted": False, "lagged": False}
    run = None                                    # (job, t_end)
    prev_frame = 0.0
    lag, stall = 1.0, None
    for t in map(float, range(1, int(end))):
        down = outage and outage[0] <= t < outage[1]
        if down:
            run = None                            # the whole inference process is down
            continue
        if outage and t == outage[1]:
            prev_frame = t - 1.0                  # live worker restarts at the edge: no frames for the outage
        if restart_at and t == restart_at:
            run = None                            # process killed: the running job has no DONE marker
            if fresh_journal_on_restart:
                jr.unlink()
            sch = log["sch"] = sched_cls(jr, out, params or Params())
            log["restarted"] = True
        if lag_at and t == lag_at - 8.0:          # the worker stalls: lag grows 1 s per step up to 8 s if not skipped
            stall, log["lagged"] = t - 1.0, True
        segs = pi_segs(t)
        frame = stall if stall is not None else t - lag
        for e in TRUTH:                           # events the live reader sees in the frames processed this step
            if prev_frame < e.wall <= frame:
                pre = sch.on_event(e)
                if pre:
                    log["preempts"].append((pre, t))
                    run = None
        prev_frame = frame
        pos = LivePos(seg_of(frame), frame - SEGS[seg_of(frame)][0], frame)
        if sch.on_live(pos, t, segs) == "skip_to_live":
            log["orders"].append(t)
            lag, stall, prev_frame = 1.0, None, t - 1.0   # skipped frames are not read
        if run and t >= run[1]:
            job = run[0]
            d = out / job.id
            d.mkdir(parents=True, exist_ok=True)
            if job.kind == "scan":
                evs = [e for e in TRUTH if any(seg_of(e.wall) == s and a <= e.pts <= b for s, a, b in job.parts)]
                (d / "events.jsonl").write_text("".join(json.dumps(S.asdict(e)) + "\n" for e in evs))
            (d / "DONE").write_text("ok")         # written last
            sch.finish(job.id, t)
            log["dones"].append((job.id, t))
            run = None
        if run is None and not sch.running:
            dec = sch.next_job(t, segs, pos)
            if dec.job:
                sch.start(dec.job, t)
                run = (dec.job, t + max(1.0, sch.estimate(dec.job, dec.job.parts)))
                log["starts"].append((dec.job.id, t, run[1], dec.job.kind, dec.job.parts))
    return log


def violations(log) -> list[str]:
    out = []
    sch = log["sch"]
    ms = sorted(sch.matches.values(), key=lambda m: m.start.wall)
    if [m.start.wall for m in ms] != [float(s) for s in STARTS]:
        out.append(f"matches found {[m.start.wall for m in ms]}")
    finals = [d for d, _ in log["dones"] if d.startswith("final_")]
    for s in STARTS:
        n = finals.count(f"final_m{s}")
        if n != 1:
            out.append(f"match {s}: {n} final passes done")
    for jid, a, b, kind, _ in log["starts"]:
        for s in STARTS:
            if a < s + MATCH_S and b > s:
                out.append(f"{jid} ran {a:.0f}..{b:.0f} during match {s}")
    if not log["orders"]:
        out.append("no skip_to_live ordered")
    if not any(1480 < g["from"] < g["to"] for g in sch.gaps):
        out.append("no gap logged for the 8 s lag")
    return out


def test_simulated_day_all_invariants(tmp_path):
    log = run_day(tmp_path)
    assert violations(log) == []
    sch = log["sch"]
    assert sch.manual == {}
    assert len(log["orders"]) == 1 and log["preempts"] == []
    assert len(sch.gaps) == 1 and sch.gaps[0]["reason"].startswith("lag 6.0")
    # the missed match (index 1) was found by a scan job, not by the live worker
    assert any(k == "scan" and any(a <= 820 - SEGS[s][0] <= b for s, a, b in parts) for _, _, _, k, parts in log["starts"])
    # the boundary match has two parts and started only after the second part held its pts window
    f = sch.jobs[f"final_m{STARTS[3]}"]
    assert len(f.parts) == 2 and f.parts[0][2] is None
    t_start = next(t for j, t, *_ in log["starts"] if j == f.id)
    assert t_start >= SEGS["d/r/003000_001.ts"][0] + (STARTS[3] + MATCH_S - 1800) + 10
    # stall began at frame 1491 (t=1492): lag passes the 5 s limit at t=1497, so the skip is ordered then, not at 8 s
    assert log["orders"] == [1497.0]
    assert any(k == "scan" and parts[0][1] <= 1491 and parts[0][2] >= 1496 for _, _, _, k, parts in log["starts"])


def test_no_backlog_start_during_a_match_and_start_refuses(tmp_path):
    log = run_day(tmp_path)
    for jid, a, b, *_ in log["starts"]:
        for s in STARTS:
            assert not (s <= a < s + MATCH_S), (jid, a, s)
    sch = Scheduler(tmp_path / "j2.jsonl", tmp_path / "o2")
    sch.on_event(ev("match_start", 400.0))
    assert sch.next_job(401.0, pi_segs(401.0)).job is None
    with pytest.raises(RuntimeError):
        sch.start(S.Job("x", "final", [["a", 0, 1]]), 401.0)


def test_restart_mid_day_loses_nothing_repeats_nothing(tmp_path):
    log = run_day(tmp_path, restart_at=1050.0)       # mid final pass of the missed match
    assert log["restarted"] and violations(log) == []
    ids = [d for d, _ in log["dones"]]
    assert len(ids) == len(set(ids)), "a job was done twice"
    starts = [j for j, *_ in log["starts"]]
    assert starts.count("final_m820") == 2           # interrupted, then run again (no DONE marker)
    assert ids.count("final_m820") == 1


def test_restart_does_not_repeat_done_job(tmp_path):
    log = run_day(tmp_path, restart_at=2000.0)
    done_before = {j for j, t in log["dones"] if t < 2000.0}
    assert done_before and not any(j in done_before for j, t, *_ in log["starts"] if t >= 2000.0)


def test_finish_without_done_marker_is_manual(tmp_path):
    sch = Scheduler(tmp_path / "j.jsonl", tmp_path / "o")
    sch.on_event(ev("match_start", 400.0))
    sch.on_event(ev("match_end", 558.0))
    job = sch.next_job(600.0, pi_segs(600.0)).job
    sch.start(job, 600.0)
    assert sch.finish(job.id, 720.0) is False
    assert job.id in sch.dead and "DONE is missing" in sch.manual["job:" + job.id]
    assert Scheduler(tmp_path / "j.jsonl", tmp_path / "o").dead == sch.dead   # survives restart


def test_end_without_start_and_manual_segment_are_manual(tmp_path):
    sch = Scheduler(tmp_path / "j.jsonl", tmp_path / "o")
    sch.on_event(ev("match_end", 558.0))
    assert any("no match_start" in r for r in sch.manual.values())
    sch.on_event(ev("match_start", 400.0))
    sch.on_event(ev("match_end", 558.0))
    segs = pi_segs(2000.0)
    segs["d/r/000000_000.ts"] = SegInfo("d/r/000000_000.ts", 1800.0, "manual", 1800.0, "SHA-256 mismatch")
    d = sch.next_job(2000.0, segs)
    assert d.job is None and any("SHA-256 mismatch" in r for r in sch.manual.values())


def test_fit_rule(tmp_path):
    sch = Scheduler(tmp_path / "j.jsonl", tmp_path / "o")
    for k, w in (("match_start", 400.0), ("match_end", 558.0), ("match_start", 820.0), ("match_end", 978.0)):
        sch.on_event(ev(k, w))
    segs = pi_segs(1000.0)
    # next expected start 1240; 120 s job at 1100 would end 1220 > 1240 - 10: waits when backlog is small
    assert sch.next_job(1100.0, segs).job is not None      # 1100 + 120 <= 1240 - 10
    d = sch.next_job(1130.0, segs)
    assert d.job is None
    assert any("next match start" in w for w in d.waiting)
    sch.p.backlog_limit = 0                           # backlog larger than the limit: runs anyway
    assert sch.next_job(1130.0, segs).job is not None


def test_torn_last_journal_line_is_counted_not_hidden(tmp_path):
    j = tmp_path / "j.jsonl"
    j.write_text(json.dumps({"rec": "gap", "segment": "a", "from": 1, "to": 2, "t": 3, "reason": "x"}) + '\n{"rec": "ev')
    assert Scheduler(j, tmp_path / "o").torn == 1
    j.write_text('{"bad\n' + json.dumps({"rec": "gap"}) + "\n")
    with pytest.raises(ValueError):
        Scheduler(j, tmp_path / "o")


def test_load_mirror_states_reads_mirror_py_format(tmp_path):
    f = tmp_path / "d/r/000000_000.ts.state.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"state": "complete", "reason": None, "held": 1800000}))
    got = S.load_mirror_states(tmp_path, lambda p, n: (n / 1000.0, 1800.0))
    assert got["d/r/000000_000.ts"] == SegInfo("d/r/000000_000.ts", 1800.0, "complete", 1800.0, None)


# ---- fault cases: each broken planner must make the invariant check fail

class NoClock(Scheduler):                             # backlog ignores the match clock and the fit rule
    def on_clock(self): return False
    def expected_next_start(self, now): return None
    def start(self, job, now): self.running = job.id; self._j({"rec": "job_start", "job": job.id, "t": now})


class NoScanIngest(Scheduler):                        # a missed match is never read from the scan output
    def _ingest(self, job, journal): pass


class TrustStart(Scheduler):                          # treats a job as done when the journal says it started
    def _done(self, job):
        return job.id in {json.loads(l).get("job") for l in self.journal.read_text().splitlines() if '"job_start"' in l}


class NoSkip(Scheduler):                              # lag limit never enforced
    def on_live(self, pos, now, segs):
        self.flush(); return None


def test_fault_backlog_ignores_match_clock_is_caught(tmp_path):
    """A final pass is pending when the next match starts: the real planner returns nothing, the faulty one a job."""
    for cls, expect_job in ((Scheduler, False), (NoClock, True)):
        sch = cls(tmp_path / cls.__name__ / "j.jsonl", tmp_path / cls.__name__ / "o")
        for k, w in (("match_start", 400.0), ("match_end", 558.0), ("match_start", 820.0)):
            sch.on_event(ev(k, w))
        assert (sch.next_job(830.0, pi_segs(830.0)).job is not None) is expect_job, cls.__name__


def test_fault_missed_match_not_found_is_caught(tmp_path):
    v = violations(run_day(tmp_path, sched_cls=NoScanIngest))
    assert any("matches found" in x or "final passes" in x for x in v), v


def test_fault_no_skip_is_caught(tmp_path):
    v = violations(run_day(tmp_path, sched_cls=NoSkip))
    assert any("skip_to_live" in x for x in v), v


def test_fault_done_without_marker_is_caught(tmp_path):
    v = violations(run_day(tmp_path, restart_at=1050.0, sched_cls=TrustStart))
    assert any("final passes" in x for x in v), v


def test_lost_journal_heals_from_done_markers(tmp_path):
    """Journal lost at restart: coverage is rescanned, but DONE markers stop any repeat of a finished final pass."""
    log = run_day(tmp_path, restart_at=1050.0, fresh_journal_on_restart=True)
    assert violations(log) == []
