"""I4 part 3: signs (team anchors) for the rolling solve, without redoing work.

`ftc_stats.track.signs.anchor_tracklets` decodes the clip from a path and reads the sign of up to 3 crops per
tracklet with OCR. In a rolling solve that repeats the same decode and the same OCR every few seconds. Three
caches, all outside the frozen file (no edit; the module globals `iter_frames` and `ctc_crop_evidence` of
`signs` are swapped only inside `SignCache.anchor`, under a lock):

1. Tracklet cache: the result for one tracklet depends only on its observations, the teams and whether it is a seed
   (min_obs). Key = hash of those. A finished tracklet is read once. (Tracklet ids change between solves; the
   key does not use ids.)
2. Crop store: the frames are not decoded again. `LiveCrops` keeps, per frame time, the crop of every detection
   box (integer box as `anchor_tracklets` rounds it). The replacement `iter_frames` yields lazy frames whose
   pixels are zero except inside those boxes. `anchor_tracklets` only reads the crop inside a tracklet box, so it
   sees the same pixels as from the real decode. `tests/live/test_live_signs.py` shows the equality against
   the real decode of the file and a fault case.
3. OCR cache: `ctc_crop_evidence` result by hash of crop pixels and teams (same input, same output).

Memory: about 0.3 MB per frame of crops (measured in the golden run, see the note).
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass

import numpy as np

from ftc_stats.track import signs as S

_LOCK = threading.Lock()
H_, W_ = 720, 1280


def int_box(b) -> tuple[int, int, int, int]:
    """The integer box `anchor_tracklets` slices with (round, clamp)."""
    x1, y1, x2, y2 = (int(round(v)) for v in b)
    return max(0, x1), max(0, y1), min(W_, x2), min(H_, y2)


class LiveCrops:
    """Crops of detection boxes per frame time (match t, 4 decimals)."""

    def __init__(self) -> None:
        self.by_t: dict[float, list[tuple[tuple[int, int, int, int], np.ndarray]]] = {}
        self.times: list[float] = []
        self.nbytes = 0

    def add(self, t: float, bgr: np.ndarray, boxes) -> None:
        t = round(float(t), 4)
        seen = set()
        out = []
        for b in boxes:
            ib = int_box(b)
            if ib in seen or ib[2] - ib[0] < 1 or ib[3] - ib[1] < 1:
                continue
            seen.add(ib)
            crop = bgr[ib[1]:ib[3], ib[0]:ib[2]].copy()
            out.append((ib, crop))
            self.nbytes += crop.nbytes
        if t not in self.by_t:
            self.times.append(t)
        self.by_t[t] = out


class _LazyFrame:
    def __init__(self, t: float, crops):
        self.match_t_s, self._crops = t, crops

    @property
    def bgr(self) -> np.ndarray:
        img = np.zeros((H_, W_, 3), np.uint8)
        for (x1, y1, x2, y2), c in self._crops:
            img[y1:y2, x1:x2] = c
        return img


def _crop_key(crop: np.ndarray, teams_key: str) -> bytes:
    h = hashlib.sha1(teams_key.encode())
    h.update(str(crop.shape).encode())
    h.update(np.ascontiguousarray(crop).tobytes())
    return h.digest()


def tracklet_key(tr: dict, is_seed: bool, teams_key: str) -> str:
    h = hashlib.sha1(teams_key.encode())
    h.update(b"S" if is_seed else b"N")
    h.update(json.dumps([[o["t"], o["box"], o["fx"], o["fy"], o["conf"]] for o in sorted(tr["obs"], key=lambda o: o["t"])]).encode())
    return h.hexdigest()


@dataclass
class SignStats:
    tracklets: int = 0
    tracklet_hits: int = 0
    ocr_calls: int = 0
    ocr_hits: int = 0


class SignCache:
    def __init__(self, crops: LiveCrops, ocr=None):
        self.crops, self.ocr = crops, ocr
        self.tr_cache: dict[str, dict] = {}
        self.ocr_cache: dict[bytes, dict | None] = {}
        self.stats = SignStats()
        self._pending, self._stale = {}, {}

    # replacements for the two module globals of signs.py (used only inside the lock)
    def _iter_frames(self, _clip, _match_start, *, t_start, t_end, fps=None, size=None, **_kw):
        for t in sorted(self.crops.times):
            if t < t_start - 1e-4:
                continue
            if t > t_end + 1e-4:
                break
            yield _LazyFrame(t, self.crops.by_t[t])

    def _ctc(self, crop, all_teams, team_alliance, ocr=None):
        key = _crop_key(crop, json.dumps([all_teams, team_alliance], sort_keys=True))
        self.stats.ocr_calls += 1
        if key in self.ocr_cache:
            self.stats.ocr_hits += 1
            return self.ocr_cache[key]
        r = self._orig_ctc(crop, all_teams, team_alliance, ocr=ocr)
        self.ocr_cache[key] = r
        return r

    def anchor(self, clip_path, match_start_s: float, tracklets: list[dict], teams: dict[str, list[str]],
               always_ids: set[int] | None = None, **kw) -> dict[int, dict]:
        """Same return as `anchor_tracklets(clip_path, match_start_s, tracklets, teams, always_ids=...)`."""
        always = always_ids or set()
        tk = json.dumps({a: [str(t) for t in v] for a, v in sorted(teams.items())})
        out: dict[int, dict] = {}
        todo, keys = [], {}
        for tr in tracklets:
            tid = int(tr["id"])
            k = tracklet_key(tr, tid in always, tk)
            keys[tid] = k
            self.stats.tracklets += 1
            if k in self.tr_cache:
                self.stats.tracklet_hits += 1
                out[tid] = json.loads(json.dumps(self.tr_cache[k]))
            else:
                todo.append(tr)
        if todo:
            with _LOCK:
                orig_if, orig_ctc = S.iter_frames, S.ctc_crop_evidence
                self._orig_ctc = orig_ctc
                S.iter_frames, S.ctc_crop_evidence = self._iter_frames, self._ctc
                try:
                    got = S.anchor_tracklets(clip_path, match_start_s, todo, teams, always_ids=always & {int(t["id"]) for t in todo},
                                             ocr=self.ocr, **kw)
                finally:
                    S.iter_frames, S.ctc_crop_evidence = orig_if, orig_ctc
            for tr in todo:
                tid = int(tr["id"])
                out[tid] = got[tid]
                self.tr_cache[keys[tid]] = json.loads(json.dumps(got[tid]))
        return out

    # ---- non-blocking use (the rolling solve): never waits for OCR
    def start_worker(self) -> None:
        self._pending: dict[str, tuple[dict, bool, dict, float]] = {}
        self._stale: dict[str, dict] = {}
        self._wake = threading.Event()
        self._stop = False
        self.worker_busy_s = 0.0
        self._working = False
        self._worker = threading.Thread(target=self._work, daemon=True)
        self._worker.start()

    def _worker_working(self) -> bool:
        return self._working

    def stop_worker(self) -> None:
        self._stop = True
        self._wake.set()
        self._worker.join()

    @staticmethod
    def _start_key(tr: dict, is_seed: bool, tk: str) -> str:
        o = sorted(tr["obs"], key=lambda o: o["t"])[0]
        return f"{tk}|{o['t']}|{o['box']}|{int(is_seed)}"

    def anchor_async(self, clip_path, match_start_s: float, tracklets: list[dict], teams: dict[str, list[str]],
                     always_ids: set[int] | None = None, min_obs: int = 15, decided: float = S.CTC_EARLY_STOP) -> dict[int, dict]:
        """Like `anchor`, but returns at once. A tracklet with an exact cached result gets it; one that has grown since
        its last read keeps the earlier read (same start, same robot) and is refreshed in the background unless that read
        was already decisive (best team ahead by `decided` nats); a new one gets no evidence (zeros) until read.
        Provisional only: the final pass uses the frozen `anchor_tracklets` on the file."""
        always = always_ids or set()
        tk = json.dumps({a: [str(t) for t in v] for a, v in sorted(teams.items())})
        all_teams = [str(t) for v in teams.values() for t in v]
        out: dict[int, dict] = {}
        for tr in tracklets:
            tid = int(tr["id"])
            is_seed = tid in always
            self.stats.tracklets += 1
            out[tid] = {"team_ll": {t: 0.0 for t in all_teams}, "reads": []}
            if len(tr["obs"]) < (2 if is_seed else min_obs):
                continue
            k = tracklet_key(tr, is_seed, tk)
            sk = self._start_key(tr, is_seed, tk)
            if k in self.tr_cache:
                self.stats.tracklet_hits += 1
                out[tid] = json.loads(json.dumps(self.tr_cache[k]))
                continue
            st = self._stale.get(sk)
            if st is not None:
                out[tid] = json.loads(json.dumps(st))
                ll = sorted(st["team_ll"].values(), reverse=True)
                if len(ll) > 1 and ll[0] - ll[1] >= decided:
                    continue
            self._pending[sk] = (tr, is_seed, teams, time.time())
            self._wake.set()
        return out

    def _work(self) -> None:
        while not self._stop:
            self._wake.wait(0.2)
            self._wake.clear()
            if self._pending:
                self._working = True
            batch = list(self._pending.items())
            for sk, _ in batch:
                self._pending.pop(sk, None)
            if not batch or self._stop:
                self._working = False
                continue
            t0 = time.time()
            by_teams: dict[str, list] = {}
            for sk, (tr, is_seed, teams, _w) in batch:
                by_teams.setdefault(json.dumps(teams, sort_keys=True), []).append((sk, tr, is_seed, teams))
            for items in by_teams.values():
                trs = [{**tr, "id": i} for i, (_sk, tr, _s, _t) in enumerate(items)]
                ids = {i for i, (_sk, _tr, s, _t) in enumerate(items) if s}
                got = self.anchor(None, 0.0, trs, items[0][3], always_ids=ids)
                tk = json.dumps({a: [str(t) for t in v] for a, v in sorted(items[0][3].items())})
                for i, (sk, _tr, _s, _t) in enumerate(items):
                    self._stale[sk] = json.loads(json.dumps(got[i]))
            self.worker_busy_s += time.time() - t0
            self._working = False
