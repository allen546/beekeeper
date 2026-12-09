"""Run the live tracker on the golden clip as a growing .ts paced at real time. Writes a run folder.

  uv run python scripts/live_golden_run.py --out DIR [--reg plate|golden] [--people-every 1] [--teams-after-s 6]

The .ts is the golden mp4 stream-copied (`ffmpeg -c copy -f mpegts`), so its PTS are the mp4's +1.4 s.
Pacing: video packet i is written when real time since start reaches its DTS minus the first DTS (as a recorder
receives it). The grower logs (end offset, wall time) so tests can measure the delay from the frame's own packet.
Outputs in DIR: live.jsonl, result.json (events, busy, cpu, stream s, sign stats), det.json, people.json, reg.json,
packets.json (pts, end offset), grow_log.json (offset, wall).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

from beekeeper.frames import FrameSource
from beekeeper.live_track import LiveConfig, LiveTracker
from ftc_stats.track.detect import load_detector

DATA = Path.home() / "Desktop/beekeeper-data"
GOLD = DATA / "golden/new_CNHAQ1-Q007"
TS = DATA / "live_track/golden.ts"
SHIFT = 1.4  # mp4 -> mpegts start offset (ffprobe: 0.294 -> 1.694)
MATCH_START_MP4 = 8.694
TEAMS = {"red": ["16093", "21981"], "blue": ["23845", "36911"]}


def packet_table(path: Path) -> list[tuple[float, float, int]]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time,dts_time,pos,size",
                          "-of", "json", str(path)], capture_output=True, check=True).stdout
    rows = []
    for p in json.loads(out)["packets"]:
        end = int(p["pos"]) + int(p["size"]) * 188 // 184 + 188
        rows.append((float(p["pts_time"]), float(p["dts_time"]), end - end % 188))
    return rows


def grower(src: Path, dst: Path, pk, closed: threading.Event, log: list) -> None:
    data = src.read_bytes()
    dst.write_bytes(b"")
    dts0 = pk[0][1]
    t0 = time.monotonic()
    pos = 0
    with open(dst, "ab") as f:
        for _pts, dts, end in sorted(pk, key=lambda r: r[1]):
            end = min(end, len(data))
            if end <= pos:
                continue
            time.sleep(max(0.0, t0 + (dts - dts0) - time.monotonic()))
            f.write(data[pos:end])
            f.flush()
            pos = end
            log.append((pos, time.time()))
        f.write(data[pos:])
        f.flush()
        log.append((len(data), time.time()))
    closed.set()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reg", choices=["plate", "golden"], default="plate")
    ap.add_argument("--people-every", type=int, default=1, help="1 = batch rule; the live default shed profile is 2")
    ap.add_argument("--teams-after-s", type=float, default=6.0, help="match seconds until the teams arrive (simulated overlay reader)")
    ap.add_argument("--final", action="store_true", help="after the live run, run final_pass into OUT/final (full batch cost, about 100-200 s)")
    ap.add_argument("--final-only", action="store_true", help="skip the live run; final_pass from the det/people/reg files already in OUT")
    ap.add_argument("--signs-min-obs", type=int, default=15)
    ap.add_argument("--solve-every", type=float, default=2.0)
    ap.add_argument("--det-batch", type=int, default=4)
    ap.add_argument("--window-s", type=float, default=30.0, help="windowed rolling solve; 0 = full solve every time (runs before 2026-12-09)")
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    work = out / "mirror"
    work.mkdir(exist_ok=True)
    live_ts = work / "golden_live.ts"
    pk = packet_table(TS)
    ms = MATCH_START_MP4 + SHIFT
    closed, log = threading.Event(), []
    from ultralytics import YOLO
    det_model = load_detector(Path("models/yolo_v3det.pt"))
    person_model = YOLO("models/yolo11n.pt")
    reg_override = json.loads((GOLD / "field.json").read_text()) if a.reg == "golden" else None
    cfg = LiveConfig(event="CNHAQ1", out_path=out / "live.jsonl", clip_path=live_ts, match_id="CNHAQ1-Q007",
                     solve_every_s=a.solve_every, window_s=a.window_s or None, det_batch=a.det_batch, people_every=a.people_every, signs_min_obs=a.signs_min_obs)
    tr = LiveTracker(cfg, det_model, person_model, reg_override=reg_override, match_start_s=ms)

    def frames():
        sent = False
        for fr in FrameSource(live_ts, closed.is_set, fps=12.5):
            yield fr
            if not sent and fr.pts - ms >= a.teams_after_s:
                tr.set_teams(TEAMS)
                sent = True

    if a.final_only:
        from beekeeper.live_final import final_pass
        det = json.loads((out / "det.json").read_text())
        t0 = time.time()
        fp = final_pass(live_ts, "CNHAQ1", ms, TEAMS, out_dir=out / "final", match_id="", live_det=det,
                        live_reg=json.loads((out / "reg.json").read_text()),
                        live_people=json.loads((out / "people.json").read_text())["samples"], model=det_model, person_model=person_model)
        (out / "final_pass.json").write_text(json.dumps({"summary": {k: fp.get(k) for k in ("status", "reason", "final_pass", "timings")},
                                                         "wall_s": time.time() - t0}))
        print("final_pass", json.dumps(fp.get("final_pass")), round(time.time() - t0, 1), "s")
        return
    th = threading.Thread(target=grower, args=(TS, live_ts, pk, closed, log))
    start = time.time()
    th.start()
    res = tr.run(frames())
    th.join()
    (out / "grow_log.json").write_text(json.dumps(log))
    (out / "packets.json").write_text(json.dumps(pk))
    det = {"fps_target": 12.5, "t_window": [cfg.t_start, cfg.t_end], "n_samples": len(res.det_samples),
           "samples": res.det_samples}
    (out / "det.json").write_text(json.dumps(det))
    (out / "people.json").write_text(json.dumps({"samples": res.people_samples}))
    (out / "reg.json").write_text(json.dumps(res.reg))
    (out / "result.json").write_text(json.dumps({
        "status": res.status, "reason": res.reason, "events": res.events, "busy": res.busy, "stream_s": res.stream_s,
        "wall_s": res.wall_s, "cpu_s": res.cpu_s, "sign_stats": res.sign_stats, "crop_bytes": res.crop_bytes,
        "shed": res.shed, "start_wall": start, "match_start_pts": ms, "teams_after_s": a.teams_after_s,
        "t_info": {str(k): v for k, v in res.t_info.items()}, "args": {k: str(v) for k, v in vars(a).items()}}))
    if a.final:
        from beekeeper.live_final import final_pass
        t0 = time.time()
        fp = final_pass(live_ts, "CNHAQ1", ms, TEAMS, out_dir=out / "final", match_id="", live_det=det, live_reg=res.reg,
                        live_people=res.people_samples if a.people_every == 1 else None, model=det_model, person_model=person_model)
        (out / "final_pass.json").write_text(json.dumps({"summary": {k: fp.get(k) for k in ("status", "reason", "final_pass", "timings")},
                                                         "wall_s": time.time() - t0}))
        print("final_pass", json.dumps(fp.get("final_pass")), round(time.time() - t0, 1), "s")
    print(json.dumps({"status": res.status, "n_det": len(res.det_samples), "stream_s": round(res.stream_s, 1), "wall_s": round(res.wall_s, 1),
                      "cpu_s": round(res.cpu_s, 1), "busy": {k: round(v, 1) for k, v in res.busy.items()}}))


if __name__ == "__main__":
    main()
