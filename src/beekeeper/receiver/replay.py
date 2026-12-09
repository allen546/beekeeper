"""Replay a recorded stream as if it were live.

The Douyu recorder (Pi clone /mnt/pi-data/ftcscout-live, src/ftcscout/douyu_live.py, branch source-quality) runs
`ffmpeg -i URL -c copy -f segment -segment_time N -reset_timestamps 1 OUT/<Beijing date>/<room>/<HHMMSS>_%03d.ts`.
Each segment file grows while it is open. When a segment closes, the recorder appends one line to OUT/manifest.jsonl:
room_id, channel, title, file (relative to OUT), start_utc, start_beijing, duration_s (ffprobe).

This module makes the same files from a recording, paced at real time (`ffmpeg -re`), so everything downstream can be
tested on any day. Manifest lines also carry `replay_of` (the source files) and `replay_start_s`, so a replay is
never mistaken for a real recording. Write to a test folder, never to a real live folder.
"""
from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

BEIJING = timezone(timedelta(hours=8))


def ffmpeg_cmd(sources: list[str], pattern: str, segment_s: float, start_s: float = 0.0,
               realtime: bool = True, duration_s: float | None = None) -> list[str]:
    """The recorder's segment command with a file input. Several .ts sources play back to back (concat protocol)."""
    src = sources[0] if len(sources) == 1 else "concat:" + "|".join(sources)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
    if realtime:
        cmd.append("-re")
    if start_s:
        cmd += ["-ss", f"{start_s:.3f}"]
    cmd += ["-i", src]
    if duration_s:
        cmd += ["-t", f"{duration_s:.3f}"]
    cmd += ["-c", "copy", "-f", "segment", "-segment_time", f"{segment_s:g}",
            "-reset_timestamps", "1", pattern]
    return cmd


def session_dir_and_prefix(out_dir: Path, room: str, now_utc: datetime) -> tuple[Path, str]:
    """OUT/<Beijing date>/<room>/ and the '<HHMMSS>_' prefix, as the recorder names them."""
    bj = now_utc.astimezone(BEIJING)
    return out_dir / bj.strftime("%Y-%m-%d") / room, bj.strftime("%H%M%S") + "_"


def manifest_entry(room: str, rel_file: str, start_utc: datetime, duration_s: float | None,
                   sources: list[str], start_s: float, channel: str = "replay", title: str = "replay") -> dict:
    return {"room_id": room, "channel": channel, "title": title, "file": rel_file,
            "start_utc": start_utc.isoformat(timespec="seconds"),
            "start_beijing": start_utc.astimezone(BEIJING).isoformat(timespec="seconds"),
            "duration_s": duration_s, "replay_of": sources, "replay_start_s": start_s}


def ffprobe_duration(p: Path) -> float | None:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                       capture_output=True, text=True)
    try:
        return round(float(r.stdout.strip()), 3)
    except ValueError:
        return None


@dataclass
class _State:
    seen: dict = field(default_factory=dict)      # path -> first-seen UTC time
    done: set = field(default_factory=set)


def _finalize(state: _State, session_dir: Path, prefix: str, out_dir: Path, room: str, sources: list[str],
              start_s: float, all_closed: bool) -> list[dict]:
    files = sorted(session_dir.glob(f"{prefix}*.ts"))
    now = datetime.now(timezone.utc)
    for p in files:
        state.seen.setdefault(p, now)
    out = []
    for p in (files if all_closed else files[:-1]):  # the last file is still open while ffmpeg runs
        if p in state.done or p.stat().st_size == 0:
            continue
        state.done.add(p)
        e = manifest_entry(room, str(p.relative_to(out_dir)), state.seen[p], ffprobe_duration(p), sources, start_s)
        with (out_dir / "manifest.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
        out.append(e)
    return out


def replay(sources: list[str], out_dir: Path, room: str = "replay", segment_s: float = 1800.0,
           start_s: float = 0.0, realtime: bool = True, poll_s: float = 1.0,
           duration_s: float | None = None) -> list[dict]:
    """Run until the sources end. Returns the manifest entries written."""
    out_dir = Path(out_dir)
    session_dir, prefix = session_dir_and_prefix(out_dir, room, datetime.now(timezone.utc))
    session_dir.mkdir(parents=True, exist_ok=True)
    if any(session_dir.glob(f"{prefix}*.ts")):
        raise FileExistsError(f"{session_dir}/{prefix}*.ts already exists")
    cmd = ffmpeg_cmd(sources, str(session_dir / f"{prefix}%03d.ts"), segment_s, start_s, realtime, duration_s)
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    state, entries = _State(), []
    while proc.poll() is None:
        entries += _finalize(state, session_dir, prefix, out_dir, room, sources, start_s, all_closed=False)
        time.sleep(poll_s)
    entries += _finalize(state, session_dir, prefix, out_dir, room, sources, start_s, all_closed=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg exited {proc.returncode}: {proc.stderr.read().decode()[-500:]}")
    return entries


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sources", nargs="+", help=".ts files, played back to back")
    ap.add_argument("--out", required=True, help="test live folder (never the real one)")
    ap.add_argument("--room", default="replay")
    ap.add_argument("--segment-s", type=float, default=1800.0, help="recorder default 1800")
    ap.add_argument("--start-s", type=float, default=0.0, help="start this far into the sources")
    ap.add_argument("--duration-s", type=float, help="stop after this much video")
    ap.add_argument("--fast", action="store_true", help="no real-time pacing (quick checks only)")
    a = ap.parse_args()
    for e in replay(a.sources, Path(a.out), a.room, a.segment_s, a.start_s, realtime=not a.fast,
                    duration_s=a.duration_s):
        print(json.dumps(e, ensure_ascii=False))
