"""I7 backlog runner: one scheduler job (final pass or scan) as its own process, so the caller can stop it when a match starts.

    python -m beekeeper.live_backlog --job JOB.json --out OUT --event CNHAQ1 [--ftcscout EVENT.json]

JOB.json is a scheduler `Job` (id, kind, parts [[segment, pts_from, pts_to]], match). Folder `OUT/jobs/<job id>/` gets
the outputs and, last, `DONE`. Exit codes: 0 done, 3 manual (`manual.json` has the reason), anything else = failed.

final: cut the match from the mirror (`-copyts -c copy -muxdelay 0`, video only, so pts equal the segment pts (without `-muxdelay 0` the TS muxer adds 1.4 s, measured on a synthetic segment); a match over 2
       segments is cut in 2 pieces and joined with the concat demuxer: the clip is ONE file, pts of part 1 unchanged,
       part 2 shifted by the duration of part 1; live detections are not reused across a boundary), then
       `live_final.final_pass` (reuses the live detections only when the live registration equals the batch one AND the
       frame grid of the live run equals the batch grid computed from the clip's packet PTS), then `stats.json`.
scan:  the overlay reader at full speed over the span; writes events.jsonl (match_start / match_end for the scheduler),
       overlay.jsonl (all overlay events) and `matches/<mid>/match.json` for each match found.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from beekeeper import live_glue as G
from beekeeper import stats_live

MANUAL = 3
FPS = 12.5


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def cut_piece(src: Path, a: float, b: float, dst: Path) -> None:
    """Cut pts [a, b] (segment pts). `-ss` and `-to` count from the file's video start time, so the start is subtracted."""
    v0 = G.ffprobe_video(src)["start"]
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-copyts", "-ss", f"{max(0.0, a - v0):.3f}", "-to", f"{b - v0:.3f}",
                        "-i", str(src), "-c", "copy", "-map", "0:v:0", "-muxdelay", "0", "-muxpreload", "0", "-f", "mpegts", str(dst)], capture_output=True, text=True)
    if r.returncode != 0 or not dst.exists() or dst.stat().st_size == 0:
        raise RuntimeError(f"cut of {src} [{a}, {b}] failed: {r.stderr[-300:]}")


def cut_clip(mirror: Path, parts: list, dst: Path) -> dict:
    """Clip over `parts` ([segment, a, b]); one piece = a plain cut, 2 pieces = concat demuxer. Returns {"start","end","pieces"}."""
    pieces = []
    for i, (seg, a, b) in enumerate(parts):
        p = dst.with_name(f"piece{i}.ts")
        cut_piece(mirror / seg, a, b, p)
        pieces.append(p)
    if len(pieces) == 1:
        pieces[0].replace(dst)
    else:
        lst = dst.with_name("concat.txt")
        lst.write_text("".join(f"file '{p.resolve()}'\n" for p in pieces))
        first = G.ffprobe_video(pieces[0])["start"]     # the concat demuxer restarts at 0; put part 1 back on its own pts
        r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                            "-output_ts_offset", f"{first:.6f}",
                            "-c", "copy", "-muxdelay", "0", "-muxpreload", "0", "-f", "mpegts", str(dst)], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"concat failed: {r.stderr[-300:]}")
        for p in pieces:
            p.unlink()
    v = G.ffprobe_video(dst)
    return {"start": v["start"], "end": v["start"] + (v["duration"] or 0.0), "pieces": len(parts)}


def packet_pts(path: Path) -> list[float]:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, check=True)
    return sorted(float(x.strip(",")) for x in r.stdout.split() if x.strip(",") not in ("", "N/A"))


def batch_grid(pts: list[float], ms: float, fps: float = FPS, t_start: float = -1.0, t_end: float = 160.5) -> list[float]:
    """The frames `iter_frames(fps=12.5, t_start=-1, t_end=160.5)` selects (ffmpeg `select` rule), from the packet PTS."""
    lo, hi, step, out, prev = ms + t_start - 1e-4, ms + t_end + 1e-4, 1.0 / fps - 1e-4, [], None
    for t in pts:
        if lo <= t <= hi and (prev is None or t - prev >= step):
            out.append(t)
            prev = t
    return out


def grid_equal(clip: Path, ms: float, live_det: dict) -> tuple[bool, str]:
    grid = batch_grid(packet_pts(clip), ms)
    live = [s["pts"] for s in live_det["samples"]]
    if len(grid) != len(live):
        return False, f"frame grid differs: batch {len(grid)} frames, live {len(live)}"
    bad = sum(1 for a, b in zip(grid, live) if abs(a - b) > 1.1e-3)
    return (bad == 0), ("grid equal" if bad == 0 else f"frame grid differs at {bad} of {len(grid)} frames")


def load_json(p: Path):
    return json.loads(Path(p).read_text())


def ftcscout_for(path: str | None, label: str):
    """FTCScout match from the event cache by the label (CNHAQ1-Q010 -> Quals 10). None when unknown; the reason is returned."""
    if not path:
        return None, "no FTCScout file given"
    import re
    from beekeeper import ftcscout_match as fsm
    m = re.search(r"-([QSF])(\d+)$", label)
    if not m:
        return None, f"no match number in {label!r}"
    level = {"Q": "Quals"}.get(m[1])
    if level is None:
        return None, f"level {m[1]} not mapped"
    try:
        return fsm.find_match(path, int(m[2]), level), None
    except (KeyError, OSError, ValueError) as e:
        return None, f"FTCScout lookup failed: {e}"


def run_final(job: dict, a, jobdir: Path) -> int:
    out = Path(a.out)
    mid = job["match"]
    mfile = out / "matches" / mid / "match.json"
    rec = load_json(mfile)
    label, ident = G.match_label(a.event, {"mid": mid, "identity": rec.get("identity")})
    if ident != "ok":
        return manual(jobdir, f"identity {rec.get('identity')}: teams unknown, no final pass")
    teams = rec["identity"]["teams"]
    t_all = time.time()
    clip = jobdir / "clip.ts"
    info = cut_clip(Path(a.mirror), job["parts"], clip)
    one = len(job["parts"]) == 1
    summ = rec.get("summary") or {}
    live_dir = out / "matches" / mid / "live"
    live_ok = one and (live_dir / "det.json").exists() and (live_dir / "reg.json").exists()
    ms = rec["start"]["pts"]
    live_det = live_reg = live_people = None
    why = "no live detections" if not live_ok else ("boundary match" if not one else None)
    if live_ok:
        live_det, live_reg = load_json(live_dir / "det.json"), load_json(live_dir / "reg.json")
        ok, why = grid_equal(clip, ms, live_det)
        if not ok:
            live_det = live_reg = None
        else:
            live_people = load_json(live_dir / "people.json")["samples"]
    if live_det is None and summ.get("start_pts") is not None:
        ms = summ["start_pts"]           # no reuse: the final overlay start (after AUTO end), as the lab did
    if ms + 160.5 > info["end"] + 0.5 or ms - 1.0 < info["start"] - 0.5:
        return manual(jobdir, f"clip {info['start']:.1f}-{info['end']:.1f} does not hold match start {ms:.1f} +-: window -1..160.5 s")
    from beekeeper.live_final import final_pass
    from ftc_stats.track.detect import load_detector
    from ultralytics import YOLO
    from beekeeper import batch
    det_model, person_model = load_detector(batch.DEFAULT_DET_WEIGHTS), YOLO(str(batch.DEFAULT_PERSON_WEIGHTS))
    res = final_pass(clip, a.event, ms, teams, out_dir=jobdir, match_id=label, live_det=live_det, live_reg=live_reg,
                     live_people=live_people, model=det_model, person_model=person_model)
    if res.get("status") != "ok":
        return manual(jobdir, f"final pass status {res.get('status')}: {res.get('reason')}")
    doc = load_json(jobdir / "tracks.json")
    tl = [stats_live.TipChange(t["side"], int(t["count"]), float(t["match_t"]), "overlay") for t in rec.get("tips", [])]
    ftc, ftc_why = ftcscout_for(a.ftcscout, label)
    st = stats_live.match_stats(doc, tl, match_id=label, ftcscout_match=ftc,
                                meta={"view": rec.get("view"), "start_s": ms, "ftcscout_note": ftc_why})
    G.write_json_atomic(jobdir / "stats.json", st)
    segs = sorted({p[0] for p in job["parts"]})
    G.write_json_atomic(jobdir / "run_record.json", G.run_record(Path(a.repo), {"job": job, "match_start_s": ms, "event": a.event}, {
        "kind": "final", "match_id": label, "clip": info, "reuse": res.get("final_pass"), "grid_check": why,
        "inputs": {s: {"path": str(Path(a.mirror) / s), "sha256": sha256_file(Path(a.mirror) / s)} for s in segs
                   if _state(Path(a.mirror), s) == "complete"},
        "wall_s": round(time.time() - t_all, 1), "timings": res.get("timings")}))
    link = out / "matches" / mid / "final"
    if not link.exists():
        link.symlink_to(Path("..") / ".." / "jobs" / job["id"])
    return 0


def _state(mirror: Path, seg: str) -> str:
    try:
        return load_json(mirror / (seg + ".state.json"))["state"]
    except (OSError, ValueError):
        return "unknown"


def manual(jobdir: Path, reason: str) -> int:
    G.write_json_atomic(jobdir / "manual.json", {"status": "manual", "reason": reason})
    print(f"manual: {reason}", file=sys.stderr)
    return MANUAL


def run_scan(job: dict, a, jobdir: Path) -> int:
    from beekeeper.frames import FrameSource
    from beekeeper.overlay_live import OverlayReader
    out, mirror = Path(a.out), Path(a.mirror)
    (seg, lo, hi), = job["parts"]
    entries = {}
    ef = out / "state" / "seg_entries.json"
    if ef.exists():
        entries = load_json(ef)
    vs = {}
    vstart = lambda s: vs.setdefault(s, G.ffprobe_video(mirror / s)["start"])  # noqa: E731
    clock = G.SegClock(lambda: entries, vstart, a.segment_s)
    book = G.MatchBook(lambda g: (seg, g), clock.wall, "scan")
    reader, t0 = OverlayReader(), time.time()
    closed = _state(mirror, seg) != "partial"
    src = FrameSource(mirror / seg, lambda: closed, fps=FPS, start_pts=lo, end_pts=hi)
    n = 0
    with open(jobdir / "overlay.jsonl", "w") as fo, open(jobdir / "events.jsonl", "w") as fe:
        def handle(evs):
            for e in evs:
                fo.write(json.dumps(e) + "\n")
                for act in book.feed(e):
                    if act[0] == "sched":
                        fe.write(json.dumps({k: v for k, v in act[1].__dict__.items() if k != "source"}) + "\n")
                    elif act[0] in ("summary", "abort"):
                        save_scan_match(out, act[1], a.event, seg)
        last = None
        for fr in src:
            n += 1
            last = fr
            handle(reader.feed(fr))
        if last is not None:
            handle(reader.finish(last.pts, last.wall_time))
        if book.cur is not None:
            book.cur.status, book.cur.reason = "manual", f"scan span ended inside the match (last pts {last.pts if last else None})"
            save_scan_match(out, book.cur, a.event, seg)
    G.write_json_atomic(jobdir / "scan.json", {"frames": n, "wall_s": round(time.time() - t0, 1), "feed_s": round(reader.feed_s, 1),
                                               "span": [seg, lo, hi], "matches": [m.mid for m in book.done]})
    return 0


def save_scan_match(out: Path, rec: G.MatchRecord, event: str, seg: str) -> None:
    f = out / "matches" / rec.mid / "match.json"
    if f.exists() and load_json(f).get("source") != "scan":
        return                                         # the live worker already wrote the richer record
    label, _ = G.match_label(event, {"mid": rec.mid, "identity": rec.identity})
    G.write_json_atomic(f, {**rec.asdict(), "label": label, "event": event, "source": "scan", "scan_segment": seg})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mirror", required=True)
    ap.add_argument("--event", required=True)
    ap.add_argument("--ftcscout")
    ap.add_argument("--segment-s", type=float, default=1800.0)
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    a = ap.parse_args(argv)
    job = load_json(a.job)
    jobdir = Path(a.out) / "jobs" / job["id"]
    jobdir.mkdir(parents=True, exist_ok=True)
    try:
        rc = run_final(job, a, jobdir) if job["kind"] == "final" else run_scan(job, a, jobdir)
    except Exception as e:  # noqa: BLE001 - a crash is a failed job (no DONE), reason on stderr and in failed.json
        G.write_json_atomic(jobdir / "failed.json", {"error": f"{type(e).__name__}: {e}"})
        raise
    if rc == 0:
        (jobdir / "DONE").write_text(str(time.time()))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
