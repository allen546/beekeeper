"""Mirror on the inference end (architecture I1): append-only copy of the receiver's segments into MIRROR/<path>.

Per segment a sidecar MIRROR/<path>.state.json holds {"state", "reason", "held"}; state is partial | complete | manual.
Bytes held = the file's real size. After a dropped link the mirror asks for from=<held>, so it has no holes and no
duplicates. The newest segment is followed first; older incomplete ones are filled only when the newest is at the live
edge. At close: size equals the receiver size and SHA-256 equals /sha, else state `manual` with the reason; the file is never
overwritten or truncated. Receipt log (JSON lines): {"t": inference-end wall time, "path", "off": offset after the read, "n"}.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import threading
import time
from pathlib import Path
from urllib.parse import quote, urlsplit

READ = 64 * 1024
SAMPLE_S = 0.25


class Mirror:
    def __init__(self, server: str, mirror: Path, log_path: Path | None = None, poll_s: float = 1.0,
                 retry_s: float = 1.0, timeout_s: float = 10.0):
        u = urlsplit(server)
        self.host, self.port = u.hostname, u.port or 80
        self.mirror, self.log_path = Path(mirror), log_path
        self.poll_s, self.retry_s, self.timeout_s = poll_s, retry_s, timeout_s
        self.stop = threading.Event()
        self.segs: dict[str, dict] = {}       # path -> latest /segments entry
        self.errors: list[str] = []           # connection problems (kept for the run record)
        self._lock = threading.Lock()
        self._log_lock = threading.Lock()
        self._workers: dict[str, threading.Thread] = {}

    # ---- state files
    def _file(self, rel): return self.mirror / rel
    def _state_file(self, rel): return self.mirror / (rel + ".state.json")

    def state(self, rel) -> dict:
        try:
            return json.loads(self._state_file(rel).read_text())
        except (OSError, ValueError):
            return {"state": "partial", "reason": None}

    def set_state(self, rel, state, reason=None):
        f = self._state_file(rel)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps({"state": state, "reason": reason, "held": self.held(rel)}))
        tmp.replace(f)

    def held(self, rel) -> int:
        try:
            return self._file(rel).stat().st_size
        except FileNotFoundError:
            return 0

    # ---- http
    def _get_json(self, path):
        c = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        try:
            c.request("GET", path)
            r = c.getresponse()
            body = r.read()
            if r.status != 200:
                raise OSError(f"{path}: HTTP {r.status} {body[:200]!r}")
            return json.loads(body)
        finally:
            c.close()

    def _log(self, rel, off, n):
        if self.log_path:
            with self._log_lock, open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": time.time(), "path": rel, "off": off, "n": n}) + "\n")

    def _fetch(self, rel, gate=None):
        """One request from the bytes held until the server ends the response. Raises on a dropped link."""
        out = self._file(rel)
        out.parent.mkdir(parents=True, exist_ok=True)
        c = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        try:
            c.request("GET", f"/seg/{quote(rel)}?from={self.held(rel)}")
            r = c.getresponse()
            if r.status != 200:
                raise OSError(f"/seg/{rel}: HTTP {r.status} {r.read()[:200]!r}")
            last = 0.0
            with open(out, "ab") as f:
                while not self.stop.is_set():
                    if gate and not gate():
                        return
                    data = r.read1(READ)
                    if not data:
                        return
                    f.write(data)
                    f.flush()
                    now = time.time()
                    if now - last >= SAMPLE_S:
                        last = now
                        self._log(rel, f.tell(), len(data))
        finally:
            c.close()

    def _finish(self, rel):
        """Called when a response ended cleanly: verify against the receiver if the segment is closed."""
        ent = next((s for s in self._get_json("/segments")["segments"] if s["path"] == rel), None)
        if ent is None:
            return
        self.segs[rel] = ent
        held = self.held(rel)
        if not ent["closed"]:
            return                                       # response ended early; keep following
        if held > ent["size"]:
            return self.set_state(rel, "manual", f"mirror holds {held} bytes, receiver has {ent['size']}")
        if held < ent["size"]:
            return                                       # more to fetch
        sha = self._get_json("/sha/" + quote(rel))
        h = hashlib.sha256()
        with open(self._file(rel), "rb") as f:
            while b := f.read(1 << 20):
                h.update(b)
        if h.hexdigest() != sha["sha256"]:
            return self.set_state(rel, "manual", f"SHA-256 mismatch: mirror {h.hexdigest()}, receiver {sha['sha256']}")
        self.set_state(rel, "complete")

    def _work(self, rel, gate=None):
        while not self.stop.is_set() and self.state(rel)["state"] == "partial":
            try:
                self._fetch(rel, gate)
                if gate and not gate():
                    self.stop.wait(0.2)
                    continue
                if not self.stop.is_set():
                    self._finish(rel)
            except (OSError, http.client.HTTPException, ValueError) as e:
                self.errors.append(f"{time.time():.3f} {rel}: {type(e).__name__}: {e}")
                self.stop.wait(self.retry_s)

    # ---- scheduling
    def _at_edge(self, newest):
        s = self.segs.get(newest)
        return s is None or self.held(newest) >= s["size"] or self.state(newest)["state"] != "partial"

    def run(self):
        """Poll /segments and keep one worker per incomplete segment; newest first, others at the live edge."""
        while not self.stop.is_set():
            try:
                segs = self._get_json("/segments")["segments"]
            except (OSError, http.client.HTTPException, ValueError) as e:
                self.errors.append(f"{time.time():.3f} /segments: {type(e).__name__}: {e}")
                self.stop.wait(self.retry_s)
                continue
            self.segs = {s["path"]: s for s in segs}
            order = sorted(self.segs)                    # names sort by date, room, HHMMSS_NNN: last = newest
            newest = order[-1] if order else None
            for rel in reversed(order):                  # newest first
                st = self.state(rel)["state"]
                t = self._workers.get(rel)
                if st != "partial" or (t and t.is_alive()):
                    continue
                gate = None if rel == newest else (lambda n=newest: self._at_edge(n))
                if gate is not None and not gate():
                    continue
                t = threading.Thread(target=self._work, args=(rel, gate), daemon=True)
                self._workers[rel] = t
                t.start()
            self.stop.wait(self.poll_s)

    def all_settled(self) -> bool:
        return bool(self.segs) and all(self.state(p)["state"] != "partial" for p in self.segs)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Mirror the receiver segments into a folder (append-only)")
    ap.add_argument("--server", required=True, help="http://HOST:PORT")
    ap.add_argument("--mirror", required=True)
    ap.add_argument("--log", help="receipt log (JSON lines)")
    a = ap.parse_args(argv)
    m = Mirror(a.server, Path(a.mirror), Path(a.log) if a.log else None)
    try:
        m.run()
    except KeyboardInterrupt:
        m.stop.set()


if __name__ == "__main__":
    main()
