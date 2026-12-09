"""I4: the live tracker. Frames in (beekeeper.frames.Frame), provisional position lines out (JSON lines).

Pieces: live_detect (detection), live_reg (registration), live_signs (sign cache), live_solve (frozen chain),
live_final (final pass). This file is the loop and the two threads:
- main thread: pull frames, register the field when it can, detect in small batches (>= 2 frames: batch size 1 gives
  slightly different numbers on mps, measured), keep crops for the sign reader;
- solver thread: every `solve_every_s` of stream time, run the frozen chain on the detections so far and write
  each position newer than the last written one (provisional, with the solve number and the wall times of its parts).
  With `window_s` set, a solve after the first team solve uses only the last `window_s` of detections (live_window);
  each solve event says its mode, and why it ran full when it did.
Teams: `set_teams({"red": [...], "blue": [...]})` any time; before that, lines have identity "seed".
No guess: if the registration is not status ok, one status line `manual` with the reason is written and no tracks follow.
"""
from __future__ import annotations

import json
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from beekeeper.live_detect import LiveDetector
from beekeeper.live_reg import register_live
from beekeeper.live_signs import LiveCrops, SignCache
from beekeeper.live_solve import solve_chain
from beekeeper.live_window import NoWindow, solve_window
from ftc_stats.field import params as field_params


@dataclass
class LiveConfig:
    event: str
    out_path: Path
    clip_path: Path                  # the mirror segment (signs of the final pass; frames of the cached signs come from crops)
    match_id: str = ""
    solve_every_s: float = 2.0
    window_s: float | None = 30.0    # windowed rolling solve (live_window): bounded cost; None = full solve every time
    det_batch: int = 4
    people_every: int = 2            # SHED (default): person boxes on every 2nd frame; 1 = every frame (the batch rule)
    plate_pre_s: float = 8.0         # plate frames from this long before match start ...
    plate_post_s: float = 12.0       # ... until this long after it (route b)
    t_start: float = -1.0
    t_end: float = 160.5
    device: str | None = None
    signs_async: bool = True         # signs read in a background thread; the solve never waits for OCR
    signs_min_obs: int = 30          # SHED (default): tracklets under 30 observations are not read live (frozen default 15)
    max_queue: int = 0               # frames waiting for detection; 0 = unbounded (golden runs). `beekeeper live` sets it, so the caller blocks and the lag rule sees it


@dataclass
class LiveResult:
    status: str = "ok"
    reason: str | None = None
    reg: dict | None = None
    det_samples: list = field(default_factory=list)
    people_samples: list = field(default_factory=list)
    t_info: dict = field(default_factory=dict)   # t -> (frame_wall, detect_done_wall)
    events: list = field(default_factory=list)   # one dict per solve
    busy: dict = field(default_factory=dict)
    stream_s: float = 0.0
    cpu_s: float = 0.0
    wall_s: float = 0.0
    sign_stats: dict = field(default_factory=dict)
    crop_bytes: int = 0
    shed: dict = field(default_factory=dict)


class LiveTracker:
    def __init__(self, cfg: LiveConfig, det_model, person_model, *, last_reg: dict | None = None, reg_override: dict | None = None,
                 match_start_s: float | None = None, p: field_params.FieldParams | None = None):
        self.cfg, self.det_model, self.person_model = cfg, det_model, person_model
        self.last_reg, self.reg_override = last_reg, reg_override
        self.match_start = match_start_s
        self.p = p or field_params.load_params()
        self.teams: dict[str, list[str]] | None = None
        self.res = LiveResult()
        self.crops = LiveCrops()
        self.signs = SignCache(self.crops)
        self.lock = threading.Lock()
        self.cv = threading.Condition(self.lock)
        self.latest_t = -1e9
        self.done = False
        self.last_written_t = -1e9
        self.solve_n = 0
        self.prev: dict | None = None     # last ok solve result (windowed solve starts from it)
        self._out = None
        self.on_solve = None             # callback(dict) after each ok solve: tracks, labels, alliance_left, t_in, solve (I7 snapshot)
        self.abort = threading.Event()   # set by the caller: stop reading frames and finish (registration switch)

    # ---- inputs from other modules
    def set_teams(self, teams: dict[str, list[str]]) -> None:
        with self.lock:
            self.teams = {a: [str(t) for t in v] for a, v in teams.items()}

    def set_match_start(self, pts: float) -> None:
        with self.lock:
            self.match_start = pts

    # ---- output
    def _emit(self, rec: dict) -> None:
        self._out.write(json.dumps(rec) + "\n")
        self._out.flush()

    # ---- main loop
    def run(self, frames) -> LiveResult:
        cfg = self.cfg
        cfg.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._out = open(cfg.out_path, "w")
        wall0, cpu0 = time.time(), time.process_time()
        q: queue.Queue = queue.Queue(maxsize=cfg.max_queue)
        threading.Thread(target=self._reader, args=(frames, q), daemon=True).start()
        solver = threading.Thread(target=self._solver, daemon=True)
        solver.start()
        self.signs.start_worker()
        busy = {"detect_s": 0.0, "solve_s": 0.0}
        ring: deque = deque(maxlen=int(3.2 * 12.5))   # frames before match start is known
        plate: list = []                              # (pts, bgr) every 0.5 s of stream
        waiting: list = []                            # detection items until the registration exists
        det: LiveDetector | None = None
        first_pts = last_pts = None
        n_fr = 0
        err = None
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    err = item
                    break
                fr = item
                first_pts = fr.pts if first_pts is None else first_pts
                last_pts = fr.pts
                if det is None and (not plate or fr.pts - plate[-1][0] >= 0.5 - 1e-6):
                    plate.append((fr.pts, fr.bgr))
                    while plate and plate[0][0] < fr.pts - (cfg.plate_pre_s + cfg.plate_post_s + 40.0):
                        plate.pop(0)
                ms = self.match_start
                if ms is None:
                    ring.append(fr)
                    continue
                for f in list(ring) + [fr]:
                    t = f.pts - ms
                    if t < cfg.t_start - 1e-6 or t > cfg.t_end + 1e-6:
                        continue
                    waiting.append((t, f.pts, f.bgr, f.wall_time))
                ring.clear()
                if det is None:
                    reg = self._maybe_register(ms, plate, waiting)
                    if reg is None:
                        continue
                    if reg.get("status") != "ok":
                        self.res.status, self.res.reason, self.res.reg = "manual", reg.get("reason"), reg
                        self._emit({"kind": "status", "status": "manual", "reason": reg.get("reason"), "wall": time.time()})
                        waiting.clear()
                        plate.clear()
                        break
                    self.res.reg = reg
                    det = LiveDetector(reg, self.det_model, self.person_model, p=self.p, device=cfg.device)
                    plate.clear()
                # detect in batches of >= 2 (the last lone frame is run alone at the end)
                while len(waiting) >= 2:
                    batch, waiting = waiting[:cfg.det_batch], waiting[cfg.det_batch:]
                    self._detect(det, batch, busy)
                    n_fr += len(batch)
            if err is not None:
                raise err
            if det is not None and waiting:
                self._detect(det, waiting, busy)
        finally:
            with self.cv:
                self.done = True
                self.cv.notify_all()
            solver.join()
            self.signs.stop_worker()
            self._out.close()
        r = self.res
        r.busy = {**busy, "solve_s": sum(e.get("solve_total_s", 0.0) for e in r.events), "signs_worker_s": self.signs.worker_busy_s}
        r.stream_s = (last_pts - first_pts) if first_pts is not None and last_pts is not None else 0.0
        r.wall_s, r.cpu_s = time.time() - wall0, time.process_time() - cpu0
        r.sign_stats = vars(self.signs.stats).copy() | {"worker_busy_s": round(self.signs.worker_busy_s, 1)}
        r.crop_bytes = self.crops.nbytes
        r.shed = {"people_every": cfg.people_every}
        return r

    def _reader(self, frames, q) -> None:
        try:
            for fr in frames:
                if self.abort.is_set():
                    break
                q.put(fr)
        except Exception as e:  # noqa: BLE001 - handed to the main loop, never swallowed
            q.put(e)
            return
        q.put(None)

    def _maybe_register(self, ms: float, plate: list, waiting: list):
        """None = not yet. Route (a) reg_override/last_reg at once; route (b) when the stream is plate_post_s past match start."""
        cfg = self.cfg
        if self.reg_override is not None:
            return self.reg_override
        if self.last_reg is not None:
            return register_live([], cfg.event, self.p, last_reg=self.last_reg)
        if not waiting or waiting[-1][0] < cfg.plate_post_s:
            return None
        frames = [b for pts, b in plate if ms - cfg.plate_pre_s <= pts <= ms + cfg.plate_post_s]
        return register_live(frames, cfg.event, self.p)

    def _detect(self, det: LiveDetector, batch: list, busy: dict) -> None:
        cfg = self.cfg
        items = [(t, pts, bgr) for t, pts, bgr, _w in batch]
        sel = [i for i, (t, *_r) in enumerate(items) if int(round((t - cfg.t_start) * 12.5)) % cfg.people_every == 0] \
            if cfg.people_every > 1 else None
        t0 = time.time()
        ds, ps = det.detect(items, people_sel=sel)
        t1 = time.time()
        busy["detect_s"] += t1 - t0
        for (t, pts, bgr, w), s in zip(batch, ds):
            self.crops.add(s["t"], bgr, [d["box"] for d in s["dets"] if d["tag"] != "out"])
            self.res.t_info[s["t"]] = (w, t1)
        with self.cv:
            self.res.det_samples.extend(ds)
            self.res.people_samples.extend(ps)
            self.latest_t = ds[-1]["t"]
            self.cv.notify_all()

    # ---- rolling solve
    def _solver(self) -> None:
        cfg = self.cfg
        next_t = None
        while True:
            with self.cv:
                while not self.done and (self.res.reg is None or self.latest_t < (next_t if next_t is not None else cfg.t_start + cfg.solve_every_s)):
                    self.cv.wait(0.05)
                if self.done and (self.res.reg is None or not self.res.det_samples):
                    return
                final = self.done
                n = len(self.res.det_samples)
                dets, people = list(self.res.det_samples), list(self.res.people_samples)
                teams = self.teams
                t_in = self.latest_t
                reg = self.res.reg
            if reg.get("status") != "ok":
                return
            self._solve_once(dets, people, teams, reg, t_in)
            next_t = t_in + cfg.solve_every_s
            if final:
                return

    def _solve_once(self, dets, people, teams, reg, t_in) -> None:
        self.solve_n += 1
        n = self.solve_n
        ms = self.match_start
        t0 = time.time()
        ev = {"kind": "solve", "solve": n, "t_in": t_in, "wall_start": t0}
        try:
            fn = self.signs.anchor_async if self.cfg.signs_async else self.signs.anchor
            anchor_fn = lambda trks, ids, tm: fn(self.cfg.clip_path, ms, trks, tm, always_ids=ids, **({"min_obs": self.cfg.signs_min_obs} if self.cfg.signs_async else {}))  # noqa: E731
            r = None
            if self.cfg.window_s and self.prev is not None:
                try:
                    r = solve_window(dets, people, teams, reg, anchor_fn, self.prev, self.cfg.window_s)
                    ev.update(mode="window", window=r["window"])
                except NoWindow as e:
                    ev["full_reason"] = str(e)
            if r is None:
                r = solve_chain(dets, people, teams, reg, anchor_fn)
                ev["mode"] = "full"
        except Exception as e:  # noqa: BLE001 - a solve that cannot decide writes no positions; reason kept
            ev.update(status="no_decision", reason=f"{type(e).__name__}: {e}", wall_end=time.time())
            ev["solve_total_s"] = ev["wall_end"] - t0
            self.res.events.append(ev)
            self._emit(ev)
            return
        t1 = time.time()
        ev.update(status="ok", identity={k: v[1] for k, v in r["labels"].items()}, wall_end=t1, solve_total_s=t1 - t0, **{k: round(v, 3) for k, v in r["timings"].items()})
        nlines = 0
        new_last = self.last_written_t
        for key, rows in r["tracks"].items():
            for row in rows:
                if row["t"] <= self.last_written_t:
                    continue
                fw, dw = self.res.t_info.get(round(row["t"], 4), (None, None))
                label, ident = r["labels"][key]
                self._emit({"kind": "pos", "match_id": self.cfg.match_id, "identity": ident, "robot": label,
                            "alliance": row.get("alliance") if ident == "team" else None,
                            "t": row["t"], "pts": round(row["t"] + ms, 4), "x_in": row.get("x_in"), "y_in": row.get("y_in"),
                            "src": row.get("src"), "provisional": True, "solve": n, "wall_frame": fw, "wall_detect": dw,
                            "wall_solve_start": t0, "wall_solve_end": t1, "wall_written": time.time()})
                nlines += 1
                new_last = max(new_last, row["t"])
        self.last_written_t = new_last
        self.prev = r
        ev["lines"] = nlines
        self.res.events.append(ev)
        self._emit(ev)
        if self.on_solve is not None:
            self.on_solve({"tracks": r["tracks"], "labels": r["labels"], "alliance_left": r["alliance_left"], "t_in": t_in,
                           "solve": n, "identity": r["identity"], "teams": r["teams"], "wall": time.time()})
