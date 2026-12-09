"""Server + mirror on localhost with a writer that grows a segment and later adds the manifest line."""
import hashlib
import http.client
import json
import threading
import time
from pathlib import Path

import pytest

from beekeeper.mirror import Mirror
from beekeeper.receiver.serve import Server, safe_path


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rnd(n, seed):
    import random
    return random.Random(seed).randbytes(n)


class Writer:
    """Recorder stand-in: a segment grows in pieces; close() adds the manifest line."""
    def __init__(self, live: Path, rel: str):
        self.live, self.rel = live, rel
        self.p = live / rel
        self.p.parent.mkdir(parents=True, exist_ok=True)
        self.p.write_bytes(b"")

    def write(self, b: bytes):
        with open(self.p, "ab") as f:
            f.write(b)

    def close(self):
        with open(self.live / "manifest.jsonl", "a") as f:
            f.write(json.dumps({"file": self.rel, "start_utc": "2026-12-08T00:00:00"}) + "\n")


@pytest.fixture
def env(tmp_path):
    live, cache, mir = tmp_path / "live", tmp_path / "cache", tmp_path / "mirror"
    live.mkdir()
    srvs = []

    def start(port=0):
        s = Server(("127.0.0.1", port), live, cache, tmp_path / "send.jsonl")
        threading.Thread(target=s.serve_forever, daemon=True).start()
        srvs.append(s)
        return s
    yield live, mir, start, tmp_path
    for s in srvs:
        s.drop_connections()
        s.shutdown()
        s.server_close()


def wait(cond, t=20):
    end = time.time() + t
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def run_mirror(url, mir, tmp, **kw):
    m = Mirror(url, mir, tmp / "recv.jsonl", poll_s=0.1, retry_s=0.1, **kw)
    th = threading.Thread(target=m.run, daemon=True)
    th.start()
    return m, th


def test_live_follow_equal_sha(env):
    live, mir, start, tmp = env
    srv = start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    w = Writer(live, "2026-12-08/r/100000_000.ts")
    m, th = run_mirror(url, mir, tmp)
    data = b""
    for i in range(6):
        b = rnd(100_000 + i, i)
        w.write(b)
        data += b
        time.sleep(0.15)
    # the mirror follows the open segment before it is closed
    assert wait(lambda: m.held("2026-12-08/r/100000_000.ts") == len(data))
    assert m.state("2026-12-08/r/100000_000.ts")["state"] == "partial"
    w.close()
    assert wait(m.all_settled)
    m.stop.set()
    rel = "2026-12-08/r/100000_000.ts"
    assert m.state(rel)["state"] == "complete"
    assert sha(mir / rel) == sha(live / rel) == hashlib.sha256(data).hexdigest()
    assert (tmp / "send.jsonl").read_text() and (tmp / "recv.jsonl").read_text()


def test_resume_after_server_restart_no_hole_no_dup(env):
    live, mir, start, tmp = env
    srv = start()
    port = srv.server_address[1]
    url = f"http://127.0.0.1:{port}"
    rel = "2026-12-08/r/100000_000.ts"
    w = Writer(live, rel)
    m, th = run_mirror(url, mir, tmp)
    data = rnd(300_000, 1)
    w.write(data)
    assert wait(lambda: m.held(rel) == len(data))
    srv.drop_connections()                      # connection dies mid-segment, then the server goes away
    srv.shutdown()
    srv.server_close()
    more = rnd(200_000, 2)
    w.write(more)
    time.sleep(0.5)
    assert m.held(rel) == len(data)             # nothing arrived while down
    start(port)                                 # same port
    w.write(rnd(50_000, 3))
    w.close()
    assert wait(m.all_settled)
    m.stop.set()
    assert m.state(rel)["state"] == "complete"
    assert (mir / rel).read_bytes() == (live / rel).read_bytes() == data + more + rnd(50_000, 3)
    assert m.errors                             # the drop was seen


def test_path_escape_refused(env):
    live, mir, start, tmp = env
    (tmp / "secret.ts").write_bytes(b"x")
    (live / "a.ts").write_bytes(b"abc")
    (live / "link.ts").symlink_to(tmp / "secret.ts")
    srv = start()
    port = srv.server_address[1]
    assert safe_path(live, "../secret.ts") is None
    assert safe_path(live, "/etc/passwd.ts") is None
    for path in ("/seg/../secret.ts", "/seg/%2e%2e/secret.ts", "/seg/link.ts", "/sha/..%2fsecret.ts",
                 "/seg//etc/hosts"):
        c = http.client.HTTPConnection("127.0.0.1", port)
        c.request("GET", path)
        r = c.getresponse()
        r.read()
        assert r.status in (403, 404), path
        assert r.status != 200
    c = http.client.HTTPConnection("127.0.0.1", port)
    c.request("GET", "/seg/a.ts?from=0&to=3")
    r = c.getresponse()
    assert r.status == 200 and r.read() == b"abc"


def test_range_and_sha_cache_outside_live(env):
    live, mir, start, tmp = env
    w = Writer(live, "d/r/1_000.ts")
    w.write(b"0123456789")
    srv = start()
    port = srv.server_address[1]

    def get(path):
        c = http.client.HTTPConnection("127.0.0.1", port)
        c.request("GET", path)
        r = c.getresponse()
        return r.status, r.read()
    assert get("/seg/d/r/1_000.ts?from=2&to=6") == (200, b"2345")
    assert get("/seg/d/r/1_000.ts?from=11")[0] == 416
    assert get("/sha/d/r/1_000.ts")[0] == 409           # open: no sha
    w.close()
    st, body = get("/sha/d/r/1_000.ts")
    assert st == 200 and json.loads(body)["sha256"] == hashlib.sha256(b"0123456789").hexdigest()
    assert list((tmp / "cache").glob("*.json")) and not list(live.rglob("*.json"))
    with pytest.raises(ValueError):
        Server(("127.0.0.1", 0), live, live / "cache")


def test_corrupted_mirror_byte_is_manual_and_not_overwritten(env):
    live, mir, start, tmp = env
    srv = start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    rel = "d/r/1_000.ts"
    w = Writer(live, rel)
    data = rnd(200_000, 5)
    w.write(data)
    m, th = run_mirror(url, mir, tmp)
    assert wait(lambda: m.held(rel) == len(data))
    bad = bytearray(data)
    bad[1000] ^= 0xFF
    (mir / rel).write_bytes(bytes(bad))          # corrupt a mirrored byte before the segment closes
    w.close()
    assert wait(m.all_settled)
    m.stop.set()
    s = m.state(rel)
    assert s["state"] == "manual" and "SHA-256 mismatch" in s["reason"]
    assert (mir / rel).read_bytes() == bytes(bad)   # never overwritten


def test_older_segments_fill_after_newest(env):
    live, mir, start, tmp = env
    a = Writer(live, "d/r/1_000.ts"); a.write(rnd(100_000, 7)); a.close()
    b = Writer(live, "d/r/1_001.ts"); b.write(rnd(100_000, 8)); b.close()
    srv = start()
    m, th = run_mirror(f"http://127.0.0.1:{srv.server_address[1]}", mir, tmp)
    assert wait(m.all_settled)
    m.stop.set()
    for rel in ("d/r/1_000.ts", "d/r/1_001.ts"):
        assert m.state(rel)["state"] == "complete" and sha(mir / rel) == sha(live / rel)
