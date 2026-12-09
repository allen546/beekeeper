"""`beekeeper live` (I7a): the inference process. Mirror + follower per room + scheduler + backlog runner, one --out folder.

OUT/
  mirror/                      the receiver segments (append-only copy) and their .state.json
  logs/mirror_recv.jsonl       receipt log (for scripts/transport_delay.py)
  matches/<mid>/lines.jsonl    live line stream (provisional positions; one line per position; solves are `kind: solve`)
  matches/<mid>/snapshot.json  latest provisional tracks + stats, rewritten atomically after each solve (revises earlier positions)
  matches/<mid>/match.json     match record: start, end, identity, TIPs, registration route and check, errors
  matches/<mid>/live/          live detections (det, people, reg) for the final pass
  matches/<mid>/final -> ../../jobs/final_<mid>   the final folder (frozen batch result, stats.json)
  jobs/<job id>/               backlog job outputs (final passes, scans), DONE marker last
  journal.jsonl                scheduler journal (events, jobs, gaps, manual)
  event_table.csv / .html      event table (final matches in the measures; provisional listed apart)
  state/                       last good registration per room and view, segment list for the scan jobs
  run_record.json              git commit, command, parameters, host, times, input segments with SHA-256 when closed
`mid` = `m<int wall of the match start>` (the scheduler's id). The human id (CNHAQ1-Q010) is in match.json and in the lines.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from beekeeper import live_glue as G
from beekeeper import event_table
from beekeeper.frames import FrameSource
from beekeeper.mirror import Mirror
from beekeeper.overlay_live import OverlayReader
from beekeeper.scheduler import LivePos, Params, Scheduler, SegInfo
from beekeeper.live_worker import MatchWorker, WorkerCtx

REPO = Path(__file__).resolve().parents[2]
RING_S, PLATE_RING_S, PLATE_STEP_S = 4.0, 9.0, 0.5


class SegView:
    """Local view of the mirror folder for the scheduler: every .ts with its state and probed pts span (cached)."""

    def __init__(self, mirror: Path):
        self.mirror, self._c, self._t = Path(mirror), {}, {}

    def _span(self, rel: str, complete: bool) -> tuple[float, float | None]:
        k = self._c.get(rel)
        if k and (k[2] or time.time() - self._t.get(rel, 0) < 3.0):
            return k[0], k[1]
        try:
            v = G.ffprobe_video(self.mirror / rel)
        except RuntimeError:
            return (k[0], k[1]) if k else (0.0, None)
        end = v["start"] + (v["duration"] or 0.0)
        self._c[rel], self._t[rel] = (end, end if complete else None, complete), time.time()
        return end, (end if complete else None)

    def vstart(self, rel: str) -> float:
        k = ("vs", rel)
        if k not in self._c:
            self._c[k] = G.ffprobe_video(self.mirror / rel)["start"]
        return self._c[k]

    def infos(self) -> dict[str, SegInfo]:
        out = {}
        for f in sorted(self.mirror.rglob("*.ts")):
            rel = f.relative_to(self.mirror).as_posix()
            if G.parse_seg(rel) is None or f.stat().st_size < 188 * 100:
                continue
            try:
                st = json.loads((self.mirror / (rel + ".state.json")).read_text())
            except (OSError, ValueError):
                st = {"state": "partial", "reason": None}
            held, dur = self._span(rel, st["state"] == "complete")
            out[rel] = SegInfo(rel, held, st["state"], dur, st.get("reason"))
        return out


class LiveApp:
    def __init__(self, a, tracker_factory):
        self.a, self.out = a, Path(a.out)
        self.mirror_dir = Path(a.mirror) if a.mirror else self.out / "mirror"
        self.factory = tracker_factory
        self.stop = threading.Event()
        self.slock = threading.Lock()           # guards the scheduler
        self.sched = Scheduler(self.out / "journal.jsonl", self.out / "jobs", Params(lag_limit_s=a.lag_limit_s))
        self.view = SegView(self.mirror_dir)
        self.mirror: Mirror | None = None
        self.clock = G.SegClock(lambda: (self.mirror.segs if self.mirror else {}), self.view.vstart, a.segment_s)
        self.regs = G.RegStore(self.out / "state")
        self.workers: dict[str, MatchWorker] = {}
        self.live_pos: LivePos | None = None
        self.proc: subprocess.Popen | None = None
        self.proc_job = None
        self.attempts: dict[str, int] = collections.Counter()
        self.skips: list = []
        self.retries: list = []
        self.fs_notes: list = []
        self.followers: dict[str, threading.Thread] = {}
        self.busy_followers = 0
        self.last_activity = time.time()
        self.errors: list[str] = []
        self.rec = G.run_record(REPO, {k: str(v) for k, v in vars(a).items()})
        self.table_lock = threading.Lock()
        self.plock = threading.Lock()           # guards self.proc

    # ---- helpers
    def log(self, msg: str) -> None:
        G.append_jsonl(self.out / "logs" / "live.jsonl", {"t": time.time(), "msg": msg})

    def rooms(self) -> set[str]:
        return {r for rel in self.view.infos() if (r := G.room_of(rel)) and (not self.a.room or r == self.a.room)}

    def newest(self, room: str) -> str | None:
        segs = sorted(rel for rel in self.view.infos() if G.room_of(rel) == room)
        return segs[-1] if segs else None

    def is_closed(self, rel: str):
        return lambda: self._state(rel) != "partial"

    def _state(self, rel: str) -> str:
        try:
            return json.loads((self.mirror_dir / (rel + ".state.json")).read_text())["state"]
        except (OSError, ValueError):
            return "partial"

    # ---- follower
    def follow(self, room: str) -> None:
        chain, reader, first = G.Chain(), OverlayReader(), True
        st = {"room": room, "ring": collections.deque(maxlen=int(RING_S * 12.5)), "plate": [], "worker": None,
              "book": None, "last_seg": None}
        st["book"] = G.MatchBook(chain.to_local, self.clock.wall, "live")
        done: str | None = None
        while not self.stop.is_set():
            seg = self.newest(room)
            if seg is None or seg == done:
                self.stop.wait(0.5)
                continue
            if st["last_seg"] and not self._contiguous(st["last_seg"], seg):
                chain.reset()
            try:
                self._run_segment(room, seg, chain, reader, st, start_at_live=first and self._state(seg) == "partial")
            except Exception as e:  # noqa: BLE001 - the follower must not die silently: logged, journaled, then retried once per segment
                import traceback
                self.errors.append(f"{room} {seg}: {type(e).__name__}: {e} | {traceback.format_exc()[-500:]}")
                self.log(f"follower error {room} {seg}: {type(e).__name__}: {e}")
                with self.slock:
                    self.sched.mark_manual(f"follower:{seg}", f"follower failed: {type(e).__name__}: {e}")
            first, done, st["last_seg"] = False, seg, seg
        self._close_match(st, "live process stopped")

    @staticmethod
    def _contiguous(prev: str, cur: str) -> bool:
        p, c = G.parse_seg(prev), G.parse_seg(cur)
        return bool(p and c and p["date"] == c["date"] and p["room"] == c["room"] and p["prefix"] == c["prefix"] and c["idx"] == p["idx"] + 1)

    def _run_segment(self, room, seg, chain, reader, st, start_at_live: bool) -> None:
        path = self.mirror_dir / seg
        src = FrameSource(path, self.is_closed(seg), fps=12.5, start_at_live=start_at_live)
        last = None
        try:
            for fr in src:
                if self.stop.is_set():
                    break
                g = chain.note(seg, fr.pts)
                gf = dataclasses.replace(fr, pts=g)
                last = gf
                self._frame(room, seg, fr, gf, path, chain, reader, st, src)
        finally:
            self.retries += [dataclasses.asdict(r) for r in src.retries]
            self.fs_notes += src.notes
        if last is not None and not self.stop.is_set():
            self._actions(st, reader.finish(last.pts, last.wall_time), seg, path)
            self.log(f"segment {seg} read to its end (closed={self._state(seg)})")

    def _frame(self, room, seg, fr, gf, path, chain, reader, st, src) -> None:
        self.last_activity = time.time()
        w = st["worker"]
        st["ring"].append(gf)
        if not st["plate"] or gf.pts - st["plate"][-1].pts >= PLATE_STEP_S - 1e-6:
            st["plate"].append(gf)
            while st["plate"] and st["plate"][0].pts < gf.pts - PLATE_RING_S:
                st["plate"].pop(0)
        self._actions(st, reader.feed(gf), seg, path)
        w = st["worker"]
        if w is not None:
            w.push(gf)
        size = path.stat().st_size
        rate = fr.bytes_read / max(fr.pts - chain.segs[-1]["first"], 1.0)         # bytes per stream second so far in this segment
        # How far the decoder is behind the file end. A tracker that cannot keep up blocks `w.push`, so it shows here too.
        lag = max(0.0, (size - fr.bytes_read) / rate) if rate > 0 else 0.0
        now = time.time()
        pos = LivePos(seg, fr.pts, now - lag)
        self.live_pos = pos
        with self.slock:
            order = self.sched.on_live(pos, now, self.view.infos())
        if order == "skip_to_live":
            rep = src.skip_to_live()
            self.skips.append({**dataclasses.asdict(rep), "segment": seg, "lag_s": round(lag, 2)})
            self.log(f"skip_to_live in {seg}: lag {lag:.1f} s, {rep.bytes_skipped} bytes skipped")

    def _actions(self, st, events: list[dict], seg: str, path: Path) -> None:
        for e in events:
            for act in st["book"].feed(e):
                k, rec = act[0], act[1]
                if k == "sched":
                    with self.slock:
                        self.sched.on_event(rec)
                    if rec.kind == "match_start":
                        self._kill_job("match started")
                elif k == "start":
                    self._start_match(st, rec, seg, path)
                elif st["worker"] is not None:
                    w = st["worker"]
                    if k == "identity":
                        w.set_identity(rec)
                    elif k == "tip":
                        w.add_tip(act[2])
                        w._write_info()
                    elif k == "end":
                        w._write_info()
                    elif k in ("summary", "abort"):
                        self._end_match(st, w, rec, k)

    def _start_match(self, st, rec, seg, path) -> None:
        pre = sorted({f.pts: f for f in list(st["plate"]) + list(st["ring"])}.values(), key=lambda f: f.pts)
        ctx = WorkerCtx(event=self.a.event, room=st["room"], view=self.a.view, match_dir=self.out / "matches" / rec.mid, clip_path=path,
                        tracker_factory=self.factory, reg_store=self.regs, threshold_in=self.a.corner_threshold_in,
                        ftcscout_for=(lambda lab: _ftc(self.a.ftcscout, lab)) if self.a.ftcscout else None)
        w = MatchWorker(rec, ctx)
        w.start(pre)
        st["worker"] = w
        self.workers[rec.mid] = w
        self.log(f"match {rec.mid} started at {seg} pts {rec.start['pts']:.2f} (+-{rec.start['err_s']:.2f}) route {w.regs['route']}")

    def _end_match(self, st, w, rec, kind) -> None:
        st["worker"] = None
        if kind == "abort":
            with self.slock:
                self.sched.mark_manual(f"match:{rec.mid}", rec.reason or "match aborted")

        def fin():
            out = w.finish()
            self.log(f"match {rec.mid} {kind}: tracker {out}")
            self.refresh_table()
        threading.Thread(target=fin, daemon=True, name=f"finish-{rec.mid}").start()

    def _close_match(self, st, reason: str) -> None:
        w = st.get("worker")
        if w is not None:
            w.rec.status, w.rec.reason = "manual", reason
            w.finish()
            st["worker"] = None

    # ---- planner and backlog processes
    def _kill_job(self, why: str) -> None:
        with self.plock:
            p = self.proc
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
                self.log(f"backlog job {self.proc_job and self.proc_job.id} stopped: {why}")
                self.proc = None

    def _spawn(self, job) -> None:
        jf = self.out / "state" / f"job_{job.id}.json"
        G.write_json_atomic(jf, dataclasses.asdict(job))
        cmd = [sys.executable, "-m", "beekeeper.live_backlog", "--job", str(jf), "--out", str(self.out), "--mirror", str(self.mirror_dir),
               "--event", self.a.event, "--segment-s", str(self.a.segment_s)]
        if self.a.ftcscout:
            cmd += ["--ftcscout", self.a.ftcscout]
        logf = open(self.out / "logs" / f"job_{job.id}.log", "ab")
        self.proc, self.proc_job = subprocess.Popen(cmd, stdout=logf, stderr=logf, cwd=REPO), job
        self.log(f"backlog job {job.id} started ({job.reason})")

    def _poll_job(self) -> None:
        with self.plock:
            p, job = self.proc, self.proc_job
            if p is None or p.poll() is None:
                return
            rc, self.proc = p.returncode, None
        now = time.time()
        with self.slock:
            if rc == 0:
                ok = self.sched.finish(job.id, now)
                self.log(f"backlog job {job.id} done={ok}")
                if ok and job.kind == "final":
                    self._after_final(job)
            elif rc == 3:
                mf = self.out / "jobs" / job.id / "manual.json"
                why = json.loads(mf.read_text())["reason"] if mf.exists() else "runner exit 3"
                self.sched.running = None
                self.sched.mark_manual(f"job:{job.id}", why, job.id)
            else:
                self.sched.running = None
                self.attempts[job.id] += 1
                self.log(f"backlog job {job.id} failed rc={rc} (attempt {self.attempts[job.id]})")
                if self.attempts[job.id] >= 2:
                    self.sched.mark_manual(f"job:{job.id}", f"runner failed twice, last exit {rc}; see logs/job_{job.id}.log", job.id)
        self.refresh_table()

    def _after_final(self, job) -> None:
        d = self.out / "jobs" / job.id
        rec = json.loads((self.out / "matches" / job.match / "match.json").read_text())
        room = rec.get("room") or self.a.room or "room"
        if (d / "field.json").exists():
            self.regs.put(room, rec.get("view") or self.a.view, d / "field.json", rec.get("label", job.match))

    def refresh_table(self) -> None:
        with self.table_lock:
            stats = []
            for mf in sorted((self.out / "matches").glob("*/match.json")):
                mid = mf.parent.name
                fs, sn = self.out / "jobs" / f"final_{mid}" / "stats.json", mf.parent / "snapshot.json"
                try:
                    if fs.exists():
                        stats.append(json.loads(fs.read_text()))
                    elif sn.exists() and (s := json.loads(sn.read_text()).get("stats")):
                        stats.append(s)
                except (OSError, ValueError) as e:
                    self.errors.append(f"table: {mid}: {e}")
            event_table.write_event_table(stats, self.out, title=f"{self.a.event} live event table")

    def plan(self) -> None:
        self._poll_job()
        if self.proc is not None:
            return
        now = time.time()
        segs = self.view.infos()
        if now - getattr(self, "_ent_t", 0) > 5 and self.mirror:
            self._ent_t = now
            G.write_json_atomic(self.out / "state" / "seg_entries.json", self.mirror.segs)
        with self.slock:
            d = self.sched.next_job(now, segs, self.live_pos)
            if d.job is not None:
                self.sched.start(d.job, now)
        if d.job is not None:
            self._spawn(d.job)
        key = (d.why, tuple(d.waiting))
        if key != getattr(self, "_last_why", None):
            self._last_why = key
            self.log(f"planner: {d.why}; waiting: {list(d.waiting)}")

    def idle_stream(self) -> bool:
        return (self.mirror is None or self.mirror.all_settled()) and time.time() - self.last_activity > self.a.exit_when_idle_s

    # ---- run
    def run(self) -> int:
        (self.out / "logs").mkdir(parents=True, exist_ok=True)
        G.write_json_atomic(self.out / "run_record.json", self.rec)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: self.stop.set())
        if self.a.server:
            self.mirror = Mirror(self.a.server, self.mirror_dir, self.out / "logs" / "mirror_recv.jsonl")
            threading.Thread(target=self.mirror.run, daemon=True, name="mirror").start()
        idle_since = None
        try:
            while not self.stop.is_set():
                for room in self.rooms():
                    if room not in self.followers:
                        t = threading.Thread(target=self.follow, args=(room,), daemon=True, name=f"follow-{room}")
                        self.followers[room] = t
                        t.start()
                self.plan()
                if self.a.exit_when_idle_s is not None and self.followers and self.idle_stream():
                    with self.slock:
                        self.sched.stream_ended("stream ended")
                    if self.proc is None and not self._pending_runnable():
                        idle_since = idle_since or time.time()
                        if time.time() - idle_since > 3:
                            self.log("idle: exit")
                            break
                    else:
                        idle_since = None
                self.stop.wait(1.0)
        finally:
            self.stop.set()
            self._kill_job("live process stopping")
            for t in list(self.followers.values()):
                t.join(timeout=30)
            if self.mirror:
                self.mirror.stop.set()
            self.refresh_table()
            self.close_record()
        return 0

    def _pending_runnable(self) -> bool:
        with self.slock:
            d = self.sched.next_job(time.time(), self.view.infos(), None)
        return d.job is not None

    def close_record(self) -> None:
        with self.slock:
            self.sched.flush()
            pend = [{"id": j.id, "kind": j.kind, "reason": j.reason} for j in list(self.sched.jobs.values())
                    if j.id not in self.sched.dead and not self.sched._done(j)]
            rec = {**self.rec, "ended": time.time(), "wall_s": round(time.time() - self.rec["started"], 1), "skips": self.skips,
                   "probe_retries": self.retries, "frame_source_notes": self.fs_notes, "gaps": self.sched.gaps, "manual": self.sched.manual, "backlog_at_exit": pend,
                   "errors": self.errors[-20:], "mirror_errors": (self.mirror.errors[-10:] if self.mirror else []),
                   "matches": {mid: {"label": w.label, "status": w.rec.status, "reason": w.rec.reason, "registration": w.regs,
                                     "snapshots": w.snap_n, "stats_s_median": sorted(w.stats_s)[len(w.stats_s) // 2] if w.stats_s else None}
                               for mid, w in self.workers.items()}}
        from beekeeper.live_backlog import sha256_file
        rec["inputs"] = {rel: {"sha256": sha256_file(self.mirror_dir / rel), "bytes": (self.mirror_dir / rel).stat().st_size}
                         for rel, s in self.view.infos().items() if s.state == "complete"}
        G.write_json_atomic(self.out / "run_record.json", rec)


def _ftc(path: str, label: str):
    from beekeeper.live_backlog import ftcscout_for
    return ftcscout_for(path, label)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="beekeeper live", description="Live tracking on the inference end: mirror the receiver, read the overlay, track, stats")
    ap.add_argument("--server", help="receiver segment server, http://HOST:PORT (omit to read a mirror folder that something else fills)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mirror", help="mirror folder (default OUT/mirror)")
    ap.add_argument("--event", required=True, help="event code, e.g. CNHAQ1 (field references and match ids)")
    ap.add_argument("--room", help="only this room (default every room in the mirror)")
    ap.add_argument("--view", default="main", help="camera view name; the last good registration is kept per room and view")
    ap.add_argument("--ftcscout", help="FTCScout event JSON (data/ftcscout_cache/2026/<EVENT>.json of the lab repo) for LEAVE/PARK truth")
    ap.add_argument("--segment-s", type=float, default=1800.0, help="recorder segment length (names the wall time of an open segment)")
    ap.add_argument("--lag-limit-s", type=float, default=5.0)
    ap.add_argument("--corner-threshold-in", type=float, default=G.CORNER_THRESHOLD_IN)
    ap.add_argument("--exit-when-idle-s", type=float, help="exit when every segment is settled, nothing was read for this long and the backlog is empty")
    ap.add_argument("--device", help="torch device for the detector (default: mps if present)")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    from ultralytics import YOLO
    from beekeeper import batch
    from beekeeper.live_track import LiveTracker
    from ftc_stats.track.detect import load_detector
    det, ppl = load_detector(batch.DEFAULT_DET_WEIGHTS), YOLO(str(batch.DEFAULT_PERSON_WEIGHTS))

    def factory(cfg, last_reg=None, reg_override=None, match_start_s=None):
        cfg.device = a.device
        return LiveTracker(cfg, det, ppl, last_reg=last_reg, reg_override=reg_override, match_start_s=match_start_s)

    return LiveApp(a, factory).run()


if __name__ == "__main__":
    raise SystemExit(main())
