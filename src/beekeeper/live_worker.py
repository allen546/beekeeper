"""I7 per-match live worker: one tracker per match, fed by the follower; snapshot after each solve; registration check.

The follower (live_main) owns the frames and the overlay reader. At `match_start` it makes a `MatchWorker` with the
frames from before the start (plate ring), then pushes every frame (global pts). The worker:
- picks the registration: the last good one of the same room and view when it passes the frozen geometry check (route a),
  else the live plate (route b, inside the tracker);
- with route a, builds the live plate from frames [start - 8 s, start + 12 s] (the tracker's own window) when it is
  ready, registers it, and compares it with the last good one at the 4 field corners. More than `threshold_in` apart:
  stop the tracker, start a new one on the plate registration from the buffered frames, and flag the match
  (`registration.switched`). The first lines (route a) stay in `lines_regA.jsonl`;
- writes `snapshot.json` (atomic) after every solve: the latest provisional tracks and stats, so earlier positions are revised;
- at the end saves the live detections (`live/det.json`, `people.json`, `reg.json`) for the final pass.
"""
from __future__ import annotations

import json
import queue
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from beekeeper import live_glue as G
from beekeeper import stats_live
from beekeeper.live_reg import register_live
from beekeeper.live_track import LiveConfig
from ftc_stats.field import params as field_params

PLATE_PRE_S, PLATE_POST_S = 8.0, 12.0   # the tracker's own plate window (LiveConfig.plate_pre_s / plate_post_s)


@dataclass
class WorkerCtx:
    event: str
    room: str
    view: str
    match_dir: Path
    clip_path: Path
    tracker_factory: Callable          # (cfg, last_reg=None, reg_override=None, match_start_s=None) -> tracker
    reg_store: G.RegStore | None = None
    threshold_in: float = G.CORNER_THRESHOLD_IN
    ftcscout_match: dict | None = None
    max_queue: int = 50
    params: field_params.FieldParams | None = None
    plate_register: Callable | None = None   # (frames_bgr) -> reg dict; default register_live(frames, event, params)
    ftcscout_for: Callable | None = None     # (label) -> (FTCScout match or None, reason)


class MatchWorker:
    def __init__(self, rec: G.MatchRecord, ctx: WorkerCtx):
        self.rec, self.ctx = rec, ctx
        self.gms = rec.start["gpts"]
        self.dir = Path(ctx.match_dir)
        self.lock = threading.Lock()
        self.timeline: list = []
        self.buf: list = []
        self.q: queue.Queue = queue.Queue(maxsize=ctx.max_queue)
        self.tracker = None
        self.thread: threading.Thread | None = None
        self.regs: dict = {"route": None, "used": None, "switched": False, "check": None, "flags": []}
        self.errors: list[str] = []
        self.plate_done = False
        self.label = rec.mid
        self.teams: dict | None = None
        self.snap_n = 0
        self.stats_s: list[float] = []
        self.finished = threading.Event()
        self._last_reg: dict | None = None

    # ---- start
    def _cfg(self, name: str) -> LiveConfig:
        return LiveConfig(event=self.ctx.event, out_path=self.dir / name, clip_path=self.ctx.clip_path, match_id=self.label,
                          max_queue=self.ctx.max_queue)

    def _gen(self, q: queue.Queue, head: list):
        yield from head
        while True:
            try:
                f = q.get(timeout=0.2)
            except queue.Empty:
                continue
            if f is None:
                return
            yield f

    def _launch(self, q, head, lines: str, **reg_kw):
        tr = self.ctx.tracker_factory(self._cfg(lines), match_start_s=self.gms, **reg_kw)
        tr.on_solve = lambda d, tr=tr: self._on_solve(tr, d)
        if self.teams:
            tr.set_teams(self.teams)
        th = threading.Thread(target=self._run, args=(tr, q, head), daemon=True, name=f"tracker-{self.rec.mid}")
        self.tracker, self.thread = tr, th
        th.start()
        return tr

    def _run(self, tr, q, head) -> None:
        try:
            tr.result = tr.run(self._gen(q, head))
        except Exception as e:  # noqa: BLE001 - kept in the match record, never swallowed
            self.errors.append(f"{type(e).__name__}: {e}")
            self.errors.append(traceback.format_exc()[-600:])
            tr.result = None

    def start(self, pre_frames: list) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.buf = list(pre_frames)
        last = self.ctx.reg_store.get(self.ctx.room, self.ctx.view) if self.ctx.reg_store else None
        reg_a = None
        if last is not None:
            chk = register_live([], self.ctx.event, self._params(), last_reg=last)
            if chk.get("status") == "ok":
                reg_a, self._last_reg = last, last
            else:
                self.regs["flags"].append(f"last good registration unusable: {chk.get('reason')}; live plate used")
        self.regs.update(route="last_good" if reg_a else "plate", used="last_good" if reg_a else "plate",
                         last_good_from=(last or {}).get("from_match"))
        self._launch(self.q, list(self.buf), "lines.jsonl", last_reg=reg_a)
        if reg_a is None:
            self.plate_done = True
            self.buf = []
        self._write_info()

    def _params(self):
        if self.ctx.params is None:
            self.ctx.params = field_params.load_params()
        return self.ctx.params

    # ---- inputs
    def set_identity(self, rec: G.MatchRecord) -> None:
        idn = rec.identity or {}
        self.label, _ = G.match_label(self.ctx.event, {"mid": rec.mid, "identity": idn})
        if self.ctx.ftcscout_for is not None:
            self.ctx.ftcscout_match, _why = self.ctx.ftcscout_for(self.label)
        if idn.get("status") == "ok" and idn.get("teams"):
            with self.lock:
                self.teams = idn["teams"]
                tr = self.tracker
            tr.cfg.match_id = self.label
            tr.set_teams(self.teams)
        self._write_info()

    def add_tip(self, tc) -> None:
        with self.lock:
            self.timeline.append(tc)

    def push(self, frame) -> None:
        """Called from the follower thread with a frame in global pts. Blocks while the tracker is behind (the lag rule sees it)."""
        with self.lock:
            if not self.plate_done:
                self.buf.append(frame)
            q = self.q
        while not self.finished.is_set():
            try:
                q.put(frame, timeout=0.5)
                break
            except queue.Full:
                if self.thread is None or not self.thread.is_alive():
                    return
        if not self.plate_done and frame.pts - self.gms >= PLATE_POST_S:
            self.plate_done = True
            threading.Thread(target=self._plate_check, daemon=True, name=f"plate-{self.rec.mid}").start()

    # ---- registration check
    def _plate_frames(self) -> list:
        with self.lock:
            frames = [f for f in self.buf if self.gms - PLATE_PRE_S <= f.pts <= self.gms + PLATE_POST_S]
        out, last = [], -1e9
        for f in sorted(frames, key=lambda f: f.pts):
            if f.pts - last >= 0.5 - 1e-6:
                out.append(f)
                last = f.pts
        return out

    def _plate_check(self) -> None:
        try:
            frames = [f.bgr for f in self._plate_frames()]
            reg = (self.ctx.plate_register(frames) if self.ctx.plate_register
                   else register_live(frames, self.ctx.event, self._params()))
            chk = G.compare_registration(self._last_reg, reg, self.ctx.threshold_in)
            chk["plate_frames"] = len(frames)
            self.regs["check"] = chk
            if chk["action"] == "plate_unavailable":
                self.regs["flags"].append(chk["reason"])
            elif chk["action"] == "switch_to_plate":
                self._switch(reg, chk)
        except Exception as e:  # noqa: BLE001
            self.regs["check"] = {"action": "check_failed", "reason": f"{type(e).__name__}: {e}"}
            self.regs["flags"].append(f"registration check failed: {e}")
        finally:
            with self.lock:
                self.buf = []
            self._write_info()

    def _switch(self, reg: dict, chk: dict) -> None:
        old, oldq, oldth = self.tracker, None, self.thread
        old.abort.set()
        with self.lock:
            oldq, head, newq = self.q, list(self.buf), queue.Queue(maxsize=self.ctx.max_queue)
            self.q = newq
        try:
            oldq.put_nowait(None)
        except queue.Full:
            pass
        oldth.join(timeout=60)
        src = self.dir / "lines.jsonl"
        if src.exists():
            src.replace(self.dir / "lines_regA.jsonl")
        self.regs.update(used="plate", switched=True)
        self.regs["flags"].append(f"registration switched to the live plate: corner error {chk['corner_in_max']} in > {chk['threshold_in']} in")
        self._launch(newq, head, "lines.jsonl", reg_override=reg)

    # ---- outputs
    def _doc(self, d: dict) -> dict:
        return {"match_id": self.label, "alliance_left": d["alliance_left"], "teams": self.teams, "tracks": d["tracks"], "provisional": True}

    def _on_solve(self, tr, d: dict) -> None:
        if tr is not self.tracker:
            return                                # an aborted tracker never overwrites the snapshot
        t0 = time.time()
        stats, err = None, None
        try:
            with self.lock:
                tl = list(self.timeline)
            stats = stats_live.live_update(self._doc(d), tl, d["t_in"], match_id=self.label, ftcscout_match=self.ctx.ftcscout_match,
                                           meta={"view": self.ctx.view, "registration": self.regs.get("used")})
        except Exception as e:  # noqa: BLE001 - recorded in the snapshot
            err = f"{type(e).__name__}: {e}"
        self.stats_s.append(time.time() - t0)
        self.snap_n += 1
        G.write_json_atomic(self.dir / "snapshot.json", {
            "match_id": self.label, "mid": self.rec.mid, "provisional": True, "solve": d["solve"], "snapshot_n": self.snap_n,
            "t_in": d["t_in"], "wall": time.time(), "identity": {k: list(v) for k, v in d["labels"].items()},
            "registration": self.regs, "alliance_left": d["alliance_left"], "teams": self.teams, "tracks": d["tracks"],
            "stats": stats, "stats_error": err, "stats_s": round(self.stats_s[-1], 3)})

    def _write_info(self) -> None:
        G.write_json_atomic(self.dir / "match.json", {**self.rec.asdict(), "label": self.label, "registration": self.regs,
                                                       "errors": self.errors, "event": self.ctx.event, "room": self.ctx.room,
                                                       "view": self.ctx.view, "clip_segment": self.ctx.clip_path.name if self.ctx.clip_path else None})

    def finish(self, timeout: float = 120.0) -> dict:
        """Match summary seen: end the frame stream, wait for the last solve, save the live detections."""
        with self.lock:
            q = self.q
        try:
            q.put(None, timeout=5)
        except queue.Full:
            self.tracker.abort.set()
        if self.thread is not None:
            self.thread.join(timeout)
        self.finished.set()
        res = getattr(self.tracker, "result", None)
        out = {"status": "manual" if res is None or res.status != "ok" else "ok",
               "reason": (res.reason if res is not None else "; ".join(self.errors)) or None}
        if res is not None and res.status == "ok":
            live = self.dir / "live"
            live.mkdir(exist_ok=True)
            G.write_json_atomic(live / "det.json", {"fps_target": 12.5, "t_window": [-1.0, 160.5], "n_samples": len(res.det_samples),
                                                    "samples": res.det_samples})
            G.write_json_atomic(live / "people.json", {"samples": res.people_samples})
            G.write_json_atomic(live / "reg.json", res.reg)
            G.write_json_atomic(live / "result.json", {"busy": res.busy, "stream_s": res.stream_s, "wall_s": res.wall_s,
                                                       "cpu_s": res.cpu_s, "n_solves": len(res.events), "shed": res.shed,
                                                       "match_start_gpts": self.gms})
        self.regs["tracker_status"] = out
        self._write_info()
        return out
