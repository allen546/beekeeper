"""Receiver segment server (architecture R2). Standard library only. Read-only on LIVE_DIR.

GET /segments                  JSON {"now_utc", "segments": [{"path","size","closed","manifest"}]}
GET /seg/<path>?from=N[&to=M]  bytes. Without `to`, an open segment is followed until it is closed and all sent.
GET /sha/<path>                SHA-256 of a closed segment, cached under CACHE_DIR (outside LIVE_DIR).
"closed" = the segment has a line in LIVE_DIR/manifest.jsonl (its `file` is relative to LIVE_DIR).
Send log (JSON lines): {"t": receiver wall time, "path", "off": offset after the chunk, "n": chunk bytes}, at most one
line per SAMPLE_S per connection.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

CHUNK = 64 * 1024
POLL_S = 0.2
SAMPLE_S = 0.25


def read_manifest(live: Path) -> dict[str, dict]:
    """file (relative to LIVE_DIR) -> manifest line. A torn last line is ignored (the writer may be mid-append)."""
    out = {}
    try:
        text = (live / "manifest.jsonl").read_text(encoding="utf-8")
    except FileNotFoundError:
        return out
    for line in text.splitlines():
        try:
            e = json.loads(line)
            out[e["file"]] = e
        except (ValueError, KeyError):
            continue
    return out


def safe_path(live: Path, rel: str) -> Path | None:
    """Resolve `rel` under LIVE_DIR. None if it leaves LIVE_DIR (.., absolute, symlink) or is not a .ts file."""
    if not rel or rel.startswith("/") or "\x00" in rel or not rel.endswith(".ts"):
        return None
    p = (live / rel).resolve()
    root = live.resolve()
    if root != p and root not in p.parents:
        return None
    return p


def list_segments(live: Path) -> list[dict]:
    man = read_manifest(live)
    segs = []
    for p in sorted(live.rglob("*.ts")):
        rel = p.relative_to(live).as_posix()
        try:
            size = p.stat().st_size
        except OSError:
            continue
        segs.append({"path": rel, "size": size, "closed": rel in man, "manifest": man.get(rel)})
    return segs


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr, live: Path, cache: Path, log_path: Path | None = None):
        live, cache = Path(live).resolve(), Path(cache).resolve()
        if cache == live or live in cache.parents:
            raise ValueError("cache dir must be outside LIVE_DIR")
        cache.mkdir(parents=True, exist_ok=True)
        self.live, self.cache, self.log_path = live, cache, log_path
        self.stop_followers = threading.Event()
        self._log_lock = threading.Lock()
        super().__init__(addr, Handler)

    def log_send(self, path: str, off: int, n: int):
        if self.log_path:
            with self._log_lock, open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": time.time(), "path": path, "off": off, "n": n}) + "\n")

    def drop_connections(self):
        """Make followers abort their connection without a clean end (used to test resume)."""
        self.stop_followers.set()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _err(self, code, msg):
        self._json(code, {"error": msg})

    def do_GET(self):
        u = urlsplit(self.path)
        q = parse_qs(u.query)
        route = u.path
        try:
            if route == "/segments":
                return self._json(200, {"now_utc": datetime.now(timezone.utc).isoformat(),
                                        "segments": list_segments(self.server.live)})
            for pre, fn in (("/seg/", self._seg), ("/sha/", self._sha)):
                if route.startswith(pre):
                    rel = unquote(route[len(pre):])
                    p = safe_path(self.server.live, rel)
                    if p is None:
                        return self._err(403, "path not allowed")
                    if not p.is_file():
                        return self._err(404, "no such segment")
                    return fn(rel, p, q)
            self._err(404, "unknown route")
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _sha(self, rel, p: Path, q):
        if rel not in read_manifest(self.server.live):
            return self._err(409, "segment not closed")
        size = p.stat().st_size
        side = self.server.cache / (hashlib.sha256(rel.encode()).hexdigest() + ".json")
        try:
            c = json.loads(side.read_text())
            if c.get("size") == size and c.get("path") == rel:
                return self._json(200, c)
        except (OSError, ValueError):
            pass
        h = hashlib.sha256()
        with p.open("rb") as f:
            while b := f.read(1 << 20):
                h.update(b)
        c = {"path": rel, "size": size, "sha256": h.hexdigest()}
        side.write_text(json.dumps(c))
        self._json(200, c)

    def _seg(self, rel, p: Path, q):
        try:
            pos = int(q.get("from", ["0"])[0])
            end = int(q["to"][0]) if "to" in q else None
        except ValueError:
            return self._err(400, "bad from/to")
        size = p.stat().st_size
        if pos < 0 or pos > size or (end is not None and (end < pos or end > size)):
            return self._err(416, f"range outside file (size {size})")
        self.send_response(200)
        self.send_header("Content-Type", "video/mp2t")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        last_log = 0.0
        with p.open("rb") as f:
            while True:
                if self.server.stop_followers.is_set():
                    self.close_connection = True      # abort: no terminating chunk
                    return
                closed = rel in read_manifest(self.server.live)   # read before stat: no race with the final bytes
                size = p.stat().st_size
                limit = size if end is None else min(end, size)
                if pos < limit:
                    f.seek(pos)
                    data = f.read(min(CHUNK, limit - pos))
                    self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
                    pos += len(data)
                    now = time.time()
                    if now - last_log >= SAMPLE_S:
                        last_log = now
                        self.server.log_send(rel, pos, len(data))
                    continue
                if (end is not None and pos >= end) or (end is None and closed):
                    break
                if end is not None and pos >= size:
                    break                              # `to` is within size by the check above; defensive
                time.sleep(POLL_S)
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Read-only segment server for a recorder LIVE_DIR")
    ap.add_argument("--live-dir", required=True)
    ap.add_argument("--cache-dir", required=True, help="SHA sidecars; must be outside LIVE_DIR")
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--log", help="send log (JSON lines)")
    a = ap.parse_args(argv)
    srv = Server((a.host, a.port), Path(a.live_dir), Path(a.cache_dir), Path(a.log) if a.log else None)
    print(f"serving {srv.live} on {a.host}:{a.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
