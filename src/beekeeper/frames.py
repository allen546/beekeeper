"""I2 frame source: follow a growing MPEG-TS file, decode with one persistent ffmpeg, yield BGR frames.

Frame selection and PTS follow the frozen `ftc_stats.clip_reader.iter_frames`: `-copyts`, a `select` filter
with the minimum step 1/fps by real source PTS (no duplicated frames), PTS read from `showinfo`.
The file is tailed by a Python thread into ffmpeg's stdin. The file is finished when `is_closed()` returns
true and all bytes are read. No silent fallback: a stalled file or a decode error raises.
"""
from __future__ import annotations

import logging
import queue
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from ftc_stats.clip_reader import _PTS_RE  # one PTS parser, same as the reference reader

_EOF = object()
TS_PACKET = 188
log = logging.getLogger("beekeeper.frames")
NO_STREAM = "does not contain any stream"  # ffmpeg's message when the probe saw no video (audio leads the video)
PROBE = ("512k", "500k")        # probesize, analyzeduration (0.5 s): small, so the first frame is not delayed
RETRY_PROBE = ("16M", "8M")     # one retry after NO_STREAM: 8 s of analysis covers the 2.6 s audio lead measured on Hangzhou CNHAQ1


class FrameSourceError(RuntimeError):
    """Decode error or other failure; the message holds the reason."""


class StalledError(FrameSourceError):
    """The file did not grow for `stall_s` seconds while not closed."""


@dataclass(frozen=True)
class Frame:
    bgr: np.ndarray  # (H, W, 3) uint8
    pts: float  # source PTS seconds, as clip_reader.FrameSample.clip_pts_s
    wall_time: float  # time.time() when the frame was yielded
    bytes_read: int  # bytes of the file fed to ffmpeg when the frame was yielded


@dataclass(frozen=True)
class ProbeRetry:
    wall_time: float
    offset: int
    probe: tuple[str, str]
    reason: str


@dataclass(frozen=True)
class SkipReport:
    wall_time: float
    frames_dropped_queued: int  # decoded frames dropped from the queue
    bytes_skipped: int  # file bytes never fed to the new decoder
    last_pts_before: float | None  # PTS of the last frame yielded before the skip
    resume_offset: int  # file offset where decoding restarted (TS packet aligned)


def build_cmd(fps: float | None, start_pts: float | None, end_pts: float | None, size: tuple[int, int],
              hwaccel: str | None, probesize: str = PROBE[0], analyzeduration: str = PROBE[1]) -> list[str]:
    # Small probe: the default (5 MB) delays the first frame by about 5 s on a 0.5 MB/s stream (measured, see tests).
    pts0 = -1e9 if start_pts is None else start_pts
    end_expr = "1e12" if end_pts is None else f"{end_pts + 1e-4:.4f}"
    sel = f"between(t\\,{pts0 - 1e-4:.4f}\\,{end_expr})"
    if fps is not None:
        sel = f"{sel}*(isnan(prev_selected_t)+gte(t-prev_selected_t\\,{1.0 / fps - 1e-4:.6f}))"
    vf = f"select='{sel}',scale={size[0]}:{size[1]},showinfo"
    hw = ["-hwaccel", hwaccel] if hwaccel else []
    return ["ffmpeg", "-hide_banner", "-nostdin", "-v", "info", *hw, "-probesize", probesize, "-analyzeduration", analyzeduration, "-copyts", "-i", "pipe:0", "-an",
            "-vf", vf, "-fps_mode", "passthrough", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]


class _Decoder:
    """One ffmpeg process fed by a tail thread from `offset`; frames land in `out` as (pts, bytes, fed)."""

    def __init__(self, path: Path, offset: int, cmd: list[str], frame_bytes: int, is_closed, stall_s: float,
                 poll_s: float, prefix: bytes = b""):
        self.prefix = prefix
        self.start_offset, self.n_frames = offset, 0
        self.path, self.frame_bytes, self.is_closed = path, frame_bytes, is_closed
        self.stall_s, self.poll_s = stall_s, poll_s
        self.fed = offset
        self.feed_error: Exception | None = None
        self.stop = threading.Event()
        self.err_tail: list[str] = []
        self.pts_q: queue.Queue = queue.Queue()
        self.out: queue.Queue = queue.Queue(maxsize=64)
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.threads = [threading.Thread(target=f, daemon=True) for f in (self._feed, self._stderr, self._stdout)]
        for t in self.threads:
            t.start()

    def _feed(self) -> None:
        stdin = self.proc.stdin
        last_growth = time.monotonic()
        try:
            with open(self.path, "rb") as f:
                if self.prefix:
                    stdin.write(self.prefix)
                f.seek(self.fed)
                while not self.stop.is_set():
                    closed = self.is_closed()  # read the flag first: bytes written before close are then all visible
                    chunk = f.read(1 << 20)
                    if chunk:
                        for i in range(0, len(chunk), 65536):   # small writes: `fed` stays within 64 KiB of what ffmpeg has taken
                            stdin.write(chunk[i:i + 65536])
                            self.fed += len(chunk[i:i + 65536])
                        last_growth = time.monotonic()
                        continue
                    if closed:
                        break
                    if time.monotonic() - last_growth > self.stall_s:
                        raise StalledError(f"{self.path} did not grow for {self.stall_s}s at {self.fed} bytes, not closed")
                    time.sleep(self.poll_s)
        except BrokenPipeError:
            pass  # ffmpeg died; its exit code and stderr are reported by the consumer
        except Exception as e:  # noqa: BLE001 - handed to the consumer, never swallowed
            self.feed_error = e
        finally:
            try:
                stdin.close()
            except Exception:  # noqa: BLE001
                pass

    def _stderr(self) -> None:
        for raw in self.proc.stderr:
            line = raw.decode(errors="replace")
            m = _PTS_RE.search(line)
            if m:
                self.pts_q.put(float(m.group(1)))
            else:
                self.err_tail.append(line)
                del self.err_tail[:-40]
        self.pts_q.put(_EOF)

    def _stdout(self) -> None:
        try:
            while True:
                buf = bytearray()
                while len(buf) < self.frame_bytes:
                    chunk = self.proc.stdout.read(self.frame_bytes - len(buf))
                    if not chunk:
                        break
                    buf += chunk
                if not buf:
                    break
                if len(buf) != self.frame_bytes:
                    self._put(FrameSourceError(f"truncated frame: {len(buf)} of {self.frame_bytes} bytes"))
                    return
                pts = self.pts_q.get()
                if pts is _EOF:
                    self._put(FrameSourceError("PTS stream ended before frame stream"))
                    return
                if not self._put((pts, bytes(buf))):
                    return
        except Exception as e:  # noqa: BLE001
            self._put(FrameSourceError(f"stdout reader failed: {e}"))
            return
        self._put(_EOF)

    def _put(self, item) -> bool:
        while not self.stop.is_set():
            try:
                self.out.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def close(self) -> int | None:
        self.stop.set()
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        for t in self.threads:
            t.join(timeout=3.0)
        return self.proc.returncode


@dataclass
class FrameSource:
    """Iterate to get `Frame`s. `skip_to_live()` may be called from the consuming thread between frames."""

    path: str | Path
    is_closed: Callable[[], bool]
    fps: float | None = 12.5
    start_pts: float | None = None  # catch-up: first frame has PTS >= start_pts
    end_pts: float | None = None
    size: tuple[int, int] = (1280, 720)
    hwaccel: str | None = None  # default software: matches the golden test
    stall_s: float = 10.0
    poll_s: float = 0.02
    start_at_live: bool = False  # restart of the inference end: begin at the file's current end (the span before is a gap for a scan job)
    skips: list[SkipReport] = field(default_factory=list)
    retries: list[ProbeRetry] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.fps is not None and self.fps <= 0:
            raise ValueError(f"fps must be positive, got {self.fps}")
        self.path = Path(self.path)
        self._dec: _Decoder | None = None
        self._skip_req = False
        self._last_pts: float | None = None
        self._closed_flag = False
        self._probe = PROBE
        self._retried = False

    def _psi_prefix(self) -> bytes:
        """The first PAT and PMT packets of the file, so a decoder that starts mid-stream knows the streams."""
        with open(self.path, "rb") as f:
            head = f.read(1 << 20)
        pat = pmt = None
        pmt_pid = None
        for i in range(0, len(head) - TS_PACKET + 1, TS_PACKET):
            pk = head[i:i + TS_PACKET]
            if pk[0] != 0x47:
                raise FrameSourceError(f"{self.path}: lost TS sync at byte {i}")
            pid = ((pk[1] & 0x1F) << 8) | pk[2]
            if pat is None and pid == 0 and pk[1] & 0x40:
                pat = pk
                ptr = pk[4]  # pointer field, then table: id(1) len(2) tsid(2) ver(1) sec(1) lastsec(1) prog(2) pid(2)
                t = 5 + ptr
                pmt_pid = ((pk[t + 10] & 0x1F) << 8) | pk[t + 11]
            elif pmt is None and pmt_pid is not None and pid == pmt_pid and pk[1] & 0x40:
                pmt = pk
            if pat and pmt:
                return pat + pmt
        raise FrameSourceError(f"{self.path}: no PAT/PMT in the first MiB")

    def _start(self, offset: int) -> _Decoder:
        prefix = self._psi_prefix() if offset else b""
        cmd = build_cmd(self.fps, self.start_pts, self.end_pts, self.size, self.hwaccel, *self._probe)
        return _Decoder(self.path, offset, cmd, self.size[0] * self.size[1] * 3, self.is_closed, self.stall_s,
                        self.poll_s, prefix)

    def skip_to_live(self) -> SkipReport:
        """Drop queued frames, kill the decoder and restart it at the file's current end (TS packet aligned).

        ffmpeg starts decoding at the first keyframe after that point, so a gap of up to one GOP follows. The
        report counts queued frames dropped and bytes skipped; frames inside the skipped bytes are not counted
        because they were never decoded (use `last_pts_before` and the next frame's PTS for the time gap).
        """
        old = self._dec
        if old is None:
            raise FrameSourceError("skip_to_live before iteration started")
        size = self.path.stat().st_size
        resume = size - size % TS_PACKET
        fed_before = old.fed
        dropped = 0
        old.stop.set()
        try:
            while True:
                item = old.out.get_nowait()
                if isinstance(item, tuple):
                    dropped += 1
        except queue.Empty:
            pass
        old.close()
        rep = SkipReport(time.time(), dropped, max(0, resume - fed_before), self._last_pts, resume)
        self.skips.append(rep)
        self._dec = self._start(resume)
        return rep

    def _probe_failed(self, dec: _Decoder) -> bool:
        """The decoder ended with no frame and ffmpeg found no stream: restart once with the larger probe, logged."""
        rc = dec.close()
        tail = "".join(dec.err_tail)
        if rc in (0, None) or NO_STREAM not in tail:
            return False
        self._retried, self._probe = True, RETRY_PROBE
        r = ProbeRetry(time.time(), dec.start_offset, RETRY_PROBE, f"ffmpeg exit {rc}: {NO_STREAM}")
        self.retries.append(r)
        log.warning("%s: probe %s found no stream (ffmpeg exit %s); retrying once from offset %d with probe %s",
                    self.path, PROBE, rc, dec.start_offset, RETRY_PROBE)
        self._dec = self._start(dec.start_offset)
        return True

    def __iter__(self) -> Iterator[Frame]:
        if self.start_at_live and self.path.stat().st_size >= TS_PACKET:
            size = self.path.stat().st_size
            self._dec = self._start(size - size % TS_PACKET)
        else:
            self._dec = self._start(0)
        clean = False
        try:
            while True:
                dec = self._dec
                try:
                    item = dec.out.get(timeout=0.2)
                except queue.Empty:
                    continue
                if item is _EOF:
                    if dec.n_frames == 0 and not self._retried and self._probe_failed(dec):
                        continue
                    break
                if isinstance(item, Exception):
                    raise item
                pts, raw = item
                dec.n_frames += 1
                if self.start_pts is not None and pts < self.start_pts - 1e-4:
                    continue
                if self.end_pts is not None and pts > self.end_pts + 1e-4:
                    break
                self._last_pts = pts
                bgr = np.frombuffer(raw, np.uint8).reshape((self.size[1], self.size[0], 3)).copy()
                yield Frame(bgr, pts, time.time(), dec.fed)
            clean = True
        finally:
            dec = self._dec
            rc = dec.close() if dec else None
            if dec is not None and dec.feed_error is not None and clean:
                raise dec.feed_error
            if clean and dec is not None and dec.start_offset > 0 and dec.n_frames == 0 and rc not in (0, None):
                # a restart after skip_to_live found no keyframe before the segment closed: the span is a gap, not a failure
                self.notes.append(f"decoder restarted at byte {dec.start_offset} produced no frame before the file closed")
            elif clean and dec is not None and self.end_pts is None and rc not in (0, None):
                raise FrameSourceError(f"ffmpeg failed ({rc}): {''.join(dec.err_tail[-10:])}")
