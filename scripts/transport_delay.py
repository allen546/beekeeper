"""Transport delay from the receiver send log and the inference-end receipt log (JSON lines {t, path, off, n}).

For each receipt (t_inf, path, off) the receiver send time of byte `off` is interpolated linearly between the two receiver
samples that bracket `off`. delay = t_inf - (t_recv - clock_offset), where clock_offset = receiver clock - inference clock
(measure it: see the run record). Receiver send time is when the server wrote the chunk to the socket, so the delay covers
send, network, and the inference-end read; it does not cover the receiver file write before the server's 0.2 s poll. Error sources:
clock offset error, the 0.25 s sample spacing (interpolation), the inference-end read size (64 KiB).
usage: transport_delay.py SEND.jsonl RECV.jsonl [RECV2.jsonl ...] --offset S [--t-min T] [--t-max T]
"""
import argparse, bisect, json, statistics
from collections import defaultdict


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def delays(send, recv, offset):
    by = defaultdict(list)
    for e in send:
        by[e["path"]].append((e["off"], e["t"]))
    for v in by.values():
        v.sort()
    out = []
    for r in recv:
        v = by.get(r["path"])
        if not v:
            continue
        offs = [o for o, _ in v]
        i = bisect.bisect_left(offs, r["off"])
        if i == 0 or i >= len(v):
            continue                      # outside the receiver samples: no bracket, skip (counted by the caller)
        (o0, t0), (o1, t1) = v[i - 1], v[i]
        tp = t0 + (t1 - t0) * (r["off"] - o0) / (o1 - o0) if o1 > o0 else t1
        out.append((r["t"], r["t"] - (tp - offset)))
    return out


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("send"); ap.add_argument("recv", nargs="+")
    ap.add_argument("--offset", type=float, required=True, help="receiver clock minus inference clock, seconds")
    ap.add_argument("--t-min", type=float, default=0); ap.add_argument("--t-max", type=float, default=1e12)
    a = ap.parse_args()
    send = load(a.send)
    recv = [r for p in a.recv for r in load(p)]
    d = delays(send, recv, a.offset)
    d = [x for t, x in d if a.t_min <= t <= a.t_max]
    print(json.dumps({"n_recv": len(recv), "n_used": len(d), "median_s": statistics.median(d), "p95_s": pct(d, .95),
                      "min_s": min(d), "max_s": max(d), "clock_offset_s": a.offset}))
