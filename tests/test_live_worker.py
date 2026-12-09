"""I7 match worker with a fake tracker (no models): registration route, plate check and switch, snapshot, finish."""
from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from beekeeper import live_glue as G
from beekeeper import live_worker as W
from beekeeper.stats_live import TipChange



def H(dx_in=0.0, dy_in=0.0, s=0.25):
    """Image pixel -> field inch (the convention of `corner_error`)."""
    return [[s, 0, -160.0 + dx_in], [0, s, -90.0 + dy_in], [0, 0, 1]]


def pt(t, x, y, tm, al):
    return {"t": round(t, 4), "team": tm, "alliance": al, "x_in": x, "y_in": y, "src": "det", "box": [0, 0, 20, 20], "conf": 0.9}


class FakeTracker:
    made: list = []

    def __init__(self, cfg, last_reg=None, reg_override=None, match_start_s=None):
        self.cfg, self.last_reg, self.reg_override, self.ms = cfg, last_reg, reg_override, match_start_s
        self.abort, self.on_solve, self.teams = threading.Event(), None, None
        self.seen: list[float] = []
        self.res = SimpleNamespace(reg=None)
        self.latest_t = -1e9
        FakeTracker.made.append(self)

    def set_teams(self, t):
        self.teams = t

    def run(self, frames):
        out = open(self.cfg.out_path, "w")
        reg = self.reg_override or self.last_reg or {"status": "ok", "H": H(), "live_source": "plate"}
        for f in frames:
            self.seen.append(f.pts)
            out.write(json.dumps({"kind": "pos", "pts": f.pts, "reg": reg.get("live_source", "x")}) + "\n")
            if len(self.seen) % 25 == 0 and self.on_solve:
                n = len(self.seen)
                tr = {"1": [pt(i * .1, -40 + i * .1, 5.0, "1", "red") for i in range(n)], "2": [pt(i * .1, 40.0, -5.0, "2", "blue") for i in range(n)]}
                self.on_solve({"tracks": tr, "labels": {"1": ("1", "team"), "2": ("2", "team")}, "alliance_left": "red", "t_in": n * .1,
                               "solve": n // 25, "identity": "team", "teams": {}, "wall": time.time()})
        out.close()
        return SimpleNamespace(status="ok", reason=None, reg=reg, det_samples=[{"t": p, "pts": p, "dets": []} for p in self.seen],
                               people_samples=[], busy={}, stream_s=1.0, wall_s=1.0, cpu_s=1.0, events=[], shed={})


def frames(t0, n, step=0.1):
    return [SimpleNamespace(pts=round(t0 + i * step, 4), bgr=np.zeros((4, 4, 3), np.uint8), wall_time=0.0, bytes_read=0) for i in range(n)]


def rec(start=100.0):
    return G.MatchRecord("m1", {"segment": "s", "pts": start, "gpts": start, "err_s": .05, "method": "leave_2:30", "wall": 1.0})


@pytest.fixture(autouse=True)
def _fake(monkeypatch):
    FakeTracker.made = []
    monkeypatch.setattr(W, "register_live", lambda frames_, event, p, last_reg=None: {**last_reg, "live_source": "last_good"} if last_reg else {"status": "ok", "H": H()})


def ctx(tmp_path, last=None, plate_h=None, thr=2.0):
    store = G.RegStore(tmp_path / "state")
    if last:
        (tmp_path / "f.json").write_text(json.dumps(last))
        store.put("room", "main", tmp_path / "f.json", "CNHAQ1-Q009")
    return W.WorkerCtx(event="CNHAQ1", room="room", view="main", match_dir=tmp_path / "m1", clip_path=tmp_path / "seg.ts",
                       tracker_factory=FakeTracker, reg_store=store, threshold_in=thr, max_queue=500,
                       plate_register=(lambda fr: {"status": "ok", "H": plate_h, "live_source": "plate"}) if plate_h else None)


def run_match(tmp_path, last=None, plate_h=None, thr=2.0, n=300):
    w = W.MatchWorker(rec(), ctx(tmp_path, last, plate_h, thr))
    pre = frames(92.0, 80)                       # 92.0 .. 99.9
    w.start(pre)
    for f in frames(100.0, n):
        w.push(f)
    time.sleep(0.5)
    out = w.finish()
    return w, out


def test_no_last_reg_uses_the_tracker_plate_route_and_writes_snapshot_with_stats(tmp_path):
    w, out = run_match(tmp_path)
    assert w.regs["route"] == "plate" and w.regs["check"] is None and not w.regs["switched"]
    snap = json.loads((tmp_path / "m1" / "snapshot.json").read_text())
    assert snap["provisional"] and snap["snapshot_n"] == w.snap_n and w.snap_n >= 5
    assert snap["stats"]["status"] == "live_provisional" and snap["stats_error"] is None
    assert not list((tmp_path / "m1").glob("*.tmp"))                       # atomic: no temp file left
    assert (tmp_path / "m1" / "live" / "det.json").exists() and out["status"] == "ok"
    assert FakeTracker.made[0].seen[0] == 92.0                              # the tracker got the frames from before the start


def test_snapshot_is_rewritten_not_appended(tmp_path):
    w, _ = run_match(tmp_path)
    snap = json.loads((tmp_path / "m1" / "snapshot.json").read_text())
    n_last = len(snap["tracks"]["1"])
    assert n_last == len(FakeTracker.made[0].seen) // 25 * 25               # the file holds the LATEST solve only
    assert snap["snapshot_n"] > 1


def test_close_plate_keeps_last_good_and_no_switch(tmp_path):
    last = {"status": "ok", "H": H(), "camera": {"params": [0]}}
    w, _ = run_match(tmp_path, last, plate_h=H(dx_in=1.0), n=300)
    assert w.regs["route"] == "last_good" and w.regs["check"]["action"] == "keep_last_good" and not w.regs["switched"]
    assert len(FakeTracker.made) == 1


def test_far_plate_switches_flags_and_loses_no_frame(tmp_path):
    last = {"status": "ok", "H": H(), "camera": {"params": [0]}}
    w, _ = run_match(tmp_path, last, plate_h=H(dx_in=3.0), n=300)
    assert w.regs["switched"] and w.regs["used"] == "plate" and w.regs["check"]["action"] == "switch_to_plate"
    assert any("switched" in f for f in w.regs["flags"])
    a, b = FakeTracker.made
    assert a.abort.is_set() and b.reg_override is not None and b.last_reg is None
    assert (tmp_path / "m1" / "lines_regA.jsonl").exists()
    assert json.loads((tmp_path / "m1" / "lines.jsonl").read_text().splitlines()[0])["reg"] == "plate"
    expect = sorted({round(p, 4) for p in a.seen} | {round(f.pts, 4) for f in frames(92.0, 80) + frames(100.0, 300)})
    assert sorted(set(b.seen)) == [p for p in expect if p >= b.seen[0]] and len(b.seen) == len(set(b.seen))   # new tracker: buffer then live, no dup
    assert b.seen[0] == 92.0
    snap = json.loads((tmp_path / "m1" / "snapshot.json").read_text())
    assert snap["registration"]["switched"]


def test_plate_not_ok_keeps_last_good_and_flags(tmp_path):
    last = {"status": "ok", "H": H(), "camera": {"params": [0]}}
    c = ctx(tmp_path, last)
    c.plate_register = lambda fr: {"status": "manual", "H": None, "reason": "band not found"}
    w = W.MatchWorker(rec(), c)
    w.start(frames(92.0, 80))
    for f in frames(100.0, 200):
        w.push(f)
    time.sleep(0.5)
    w.finish()
    assert w.regs["check"]["action"] == "plate_unavailable" and not w.regs["switched"]
    assert any("band not found" in f for f in w.regs["flags"])


def test_unusable_last_reg_falls_to_plate_route_with_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "register_live", lambda frames_, event, p, last_reg=None: {"status": "manual", "reason": "geometry"} if last_reg else {"status": "ok"})
    w, _ = run_match(tmp_path, {"status": "ok", "H": H(), "camera": {"params": [0]}})
    assert w.regs["route"] == "plate" and any("unusable" in f for f in w.regs["flags"])


def test_teams_tips_and_label_reach_tracker_and_stats(tmp_path):
    w = W.MatchWorker(rec(), ctx(tmp_path))
    w.start(frames(92.0, 10))
    r = rec()
    r.identity = {"status": "ok", "label": "Q010", "teams": {"red": ["1", "2"], "blue": ["3", "4"]}, "reason": None}
    w.set_identity(r)
    w.add_tip(TipChange("red", 1, 20.0, "overlay"))
    for f in frames(100.0, 100):
        w.push(f)
    time.sleep(0.4)
    w.finish()
    t = FakeTracker.made[0]
    assert t.teams == {"red": ["1", "2"], "blue": ["3", "4"]} and t.cfg.match_id == "CNHAQ1-Q010"
    snap = json.loads((tmp_path / "m1" / "snapshot.json").read_text())
    assert snap["match_id"] == "CNHAQ1-Q010" and snap["stats"]["level1"]["red"]["tip_times"] == [20.0]
    assert json.loads((tmp_path / "m1" / "match.json").read_text())["label"] == "CNHAQ1-Q010"
