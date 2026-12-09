"""Group coarse clock reads of one raw file into match candidates.

Clock rule (measured 2026-11-30, docs/measurements/2026-11-30-clock-rounding.md): the clock rounds
up, so a read of value v (seconds) at source time t means elapsed match time e in:
    AUTO     (robot icon)   v in 1..150 : e in [150 - v, 151 - v)
    TRANSIT  (hand icon)    v in 1..8   : e in [38 - v, 39 - v)
    TELEOP   (gamepad icon) v in 1..120 : e in [158 - v, 159 - v)
and the match start lies in (t - e_hi, t - e_lo]. Reads of one match agree on the start; matches are
minutes apart. So implied starts are clustered (CLUSTER_TOL); a cluster is one candidate, isolated
reads (misreads) are dropped and counted. Reads with no icon (pre-match 2:30 hold, post-match 0:00,
preview-bar countdowns) carry no timing and are ignored here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CLUSTER_TOL_S = 1.2
MIN_READS = 2
MIN_RUN_S = 8.0  # Allen 2026-11-30: runs with <= 8 s of ticking clock have no value
NOMINAL_S = 158.0
ICON_ANCHOR = {"robot": (150, 151, 150), "hand": (38, 39, 8), "gamepad": (158, 159, 120)}


@dataclass(frozen=True)
class Read:
    t: float  # source PTS
    icon: str | None  # robot | hand | gamepad | none | None (unreadable)
    value_s: int | None  # clock value in seconds, None if unreadable


@dataclass
class MatchCandidate:
    rel: str
    start_lo: float
    start_hi: float
    e_min: float  # smallest elapsed time observed
    e_max: float  # largest elapsed time observed
    n_reads: int
    reads_t: list[float] = field(default_factory=list)

    @property
    def start_est(self) -> float:
        return (self.start_lo + self.start_hi) / 2


def coverage(c: MatchCandidate, start_s: float | None, end_s: float | None, span: tuple[float, float] | None,
             pre_s: float, post_s: float) -> str:
    """The one place that decides "full" or "partial". Full needs both: the clock reads span the match
    (e_min <= 25, e_max >= 135) and the match window lies inside the file: start - pre_s >= span start and
    end + post_s <= span end (span = (start_time_s, start_time_s + duration_s) in source PTS). When start,
    end or span is unknown the record is "partial" (no default to full). CNSHQ2-Q027: start -7.6 s -> partial."""
    if not (c.e_min <= 25.0 and c.e_max >= 135.0):
        return "partial"
    if start_s is None or end_s is None or span is None:
        return "partial"
    return "full" if start_s - pre_s >= span[0] and end_s + post_s <= span[1] else "partial"


def implied_start(r: Read) -> tuple[float, float] | None:
    """(lo, hi] interval of the match start implied by one read, or None if it carries no timing."""
    if r.icon not in ICON_ANCHOR or r.value_s is None:
        return None
    a, b, vmax = ICON_ANCHOR[r.icon]
    if not 1 <= r.value_s <= vmax:
        return None
    e_lo, e_hi = a - r.value_s, b - r.value_s
    return r.t - e_hi, r.t - e_lo


def group(rel: str, reads: list[Read]) -> tuple[list[MatchCandidate], dict]:
    """Candidates sorted by start, plus counts of what was dropped and why."""
    iv = [(implied_start(r), r) for r in reads]
    iv = [(i, r) for i, r in iv if i is not None]
    iv.sort(key=lambda x: (x[0][0] + x[0][1]) / 2)
    clusters: list[list] = []
    for i, r in iv:
        mid = (i[0] + i[1]) / 2
        if clusters and mid - clusters[-1][-1][2] <= CLUSTER_TOL_S:
            clusters[-1].append((i, r, mid))
        else:
            clusters.append([(i, r, mid)])
    out, dropped = [], {"isolated_reads": 0, "short_run_le_8s": 0, "inconsistent": 0}
    for c in clusters:
        if len(c) < MIN_READS:
            dropped["isolated_reads"] += len(c)
            continue
        lo = max(i[0] for i, _, _ in c)
        hi = min(i[1] for i, _, _ in c)
        if lo > hi:  # reads disagree by more than their 1 s windows: use the median, flag by widening
            mids = np.array([m for _, _, m in c])
            lo, hi = float(np.median(mids) - 0.5), float(np.median(mids) + 0.5)
            dropped["inconsistent"] += 1
        ts = sorted(r.t for _, r, _ in c)
        start = (lo + hi) / 2
        e_min, e_max = ts[0] - start, ts[-1] - start
        if e_max - e_min <= MIN_RUN_S:
            dropped["short_run_le_8s"] += 1
            continue
        out.append(MatchCandidate(rel, lo, hi, e_min, e_max, len(c), ts))
    return sorted(out, key=lambda m: m.start_lo), dropped
