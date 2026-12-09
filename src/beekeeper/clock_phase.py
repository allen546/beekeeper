"""I3 match clock state machine (pure logic): clock reads in, JSON-able events out.

Constants and rules come from the frozen lab code, none are new:
  - clock rounding and icon anchors: `ftc_stats.stage1.candidates` (ICON_ANCHOR, implied_start):
    a read of value v with the robot icon means elapsed match time e in [150 - v, 151 - v), so the clock
    leaves 2:30 at e = 1.0; the hand icon appears at e = 30.0 (AUTO end) and the gamepad icon at e = 38.0
    (TELEOP start); 0:00 shows at e = 158.0 (`candidates.NOMINAL_S`, `verify.expected`).
  - tolerances: `verify.TICK_TOL_S`, `verify.MAX_NONE_RUN_S`, `verify.MAX_NO_BAR_S`.
The start of a match is an interval (lo, hi] of source PTS. Each anchor is a transition seen between two
reads (the tick lies between them), so the interval is as wide as the gap between the reads:
  leave_2:30  : the read after 2:30 shows 149          -> start in (t_prev - 1,  t - 1]    (provisional)
  auto_end    : first hand icon after robot icons       -> start in (t_prev - 30, t - 30]   (primary, lab method)
  teleop_start: first gamepad icon after hand icons     -> start in (t_prev - 38, t - 38]   (cross-check)
  coarse      : no previous read in the old state       -> implied_start of the single read (1 s wide)
Events: bar, phase, clock, match_start, match_start_update, start_conflict, clock_unread, match_end,
match_abort. Every event has `type`, `pts` (source PTS of the frame that made it known) and `wall_time`.
"""
from __future__ import annotations

from ftc_stats.stage1 import candidates, verify
from ftc_stats.stage1.clock import ClockRead

PRE, AUTO, TRANSITION, TELEOP, END = "pre", "AUTO", "transition", "TELEOP", "end"
ICON_PHASE = {"robot": AUTO, "hand": TRANSITION, "gamepad": TELEOP}
RANK = {AUTO: 1, TRANSITION: 2, TELEOP: 3}
OFFSET = {"leave_2:30": 1.0, "auto_end": 30.0, "teleop_start": 38.0}  # elapsed time at the tick
PRIORITY = ("auto_end", "teleop_start", "leave_2:30", "coarse")
ABORT_NO_BAR_S = 30.0  # bar missing this long inside a match: the match is dropped, never guessed


class MatchClock:
    def __init__(self) -> None:
        self.phase: str | None = None
        self._bar_seen_pts: float | None = None
        self._bar_lost = False
        self._none_since: float | None = None
        self._none_flagged = False
        self._last_value: tuple | None = None
        self.prev: tuple[float, str | None, int] | None = None  # last readable (pts, icon, value)
        self._reset_match()

    def _reset_match(self) -> None:
        self.anchors: dict[str, tuple[float, float]] = {}
        self.start_sent: tuple[float, float, str] | None = None
        self.conflict = False
        self.robot_icon_pts: float | None = None
        self.end_pts: float | None = None

    # ---- start estimate ----
    def start(self) -> tuple[float, float, str] | None:
        """(lo, hi, method) of the primary anchor, or None."""
        for name in PRIORITY:
            if name in self.anchors:
                return (*self.anchors[name], name)
        return None

    def _set_anchor(self, name: str, lo: float, hi: float, pts: float, wall: float, out: list[dict]) -> None:
        self.anchors[name] = (lo, hi)
        s = self.start()
        for other, (olo, ohi) in self.anchors.items():
            if other not in OFFSET or other == s[2]:
                continue
            if abs((olo + ohi) / 2 - (s[0] + s[1]) / 2) > verify.TICK_TOL_S + (s[1] - s[0]) / 2 + (ohi - olo) / 2:
                self.conflict = True
                out.append({"type": "start_conflict", "pts": pts, "wall_time": wall, "primary": [s[0], s[1], s[2]],
                            "other": [olo, ohi, other], "tick_tol_s": verify.TICK_TOL_S})
        if self.start_sent is None or (s[0], s[1]) != self.start_sent[:2]:
            kind = "match_start" if self.start_sent is None else "match_start_update"
            self.start_sent = s
            mid = (s[0] + s[1]) / 2
            ev = {"type": kind, "pts": mid, "wall_time": wall - (pts - mid), "err_s": (s[1] - s[0]) / 2, "method": s[2],
                  "lo": s[0], "hi": s[1], "known_at_pts": pts, "known_at_wall_time": wall}
            if kind == "match_start":
                ev["robot_icon_pts"] = self.robot_icon_pts
            out.append(ev)

    # ---- one frame ----
    def update(self, pts: float, wall: float, bar: bool, read: ClockRead | None) -> list[dict]:
        out: list[dict] = []
        if not bar:
            self._no_bar(pts, wall, out)
            return out
        if self._bar_lost:
            out.append({"type": "bar", "present": True, "pts": pts, "wall_time": wall, "gap_s": pts - self._bar_seen_pts})
            self._bar_lost = False
        self._bar_seen_pts = pts
        if read is None or read.value_s is None:
            self._unread(pts, wall, out)
            return out
        self._none_since, self._none_flagged = None, False
        icon, v = read.icon, read.value_s
        if (icon, v) != self._last_value:
            self._last_value = (icon, v)
            out.append({"type": "clock", "pts": pts, "wall_time": wall, "icon": icon, "value_s": v, "text": read.text})
        self._phase(pts, wall, icon, v, out)
        self.prev = (pts, icon, v)
        return out

    def _no_bar(self, pts: float, wall: float, out: list[dict]) -> None:
        if self._bar_seen_pts is None:
            return
        gap = pts - self._bar_seen_pts
        if gap >= verify.MAX_NO_BAR_S and not self._bar_lost:
            self._bar_lost = True
            out.append({"type": "bar", "present": False, "pts": pts, "wall_time": wall, "since_pts": self._bar_seen_pts})
        if gap >= ABORT_NO_BAR_S and self.phase in RANK:
            self._abort("bar_absent", pts, wall, out)

    def _unread(self, pts: float, wall: float, out: list[dict]) -> None:
        if self._none_since is None:
            self._none_since = pts
        if pts - self._none_since >= verify.MAX_NONE_RUN_S and not self._none_flagged:
            self._none_flagged = True
            out.append({"type": "clock_unread", "pts": pts, "wall_time": wall, "since_pts": self._none_since,
                        "reason": "bar_present_value_unreadable"})

    def _abort(self, reason: str, pts: float, wall: float, out: list[dict]) -> None:
        out.append({"type": "match_abort", "pts": pts, "wall_time": wall, "reason": reason, "status": "manual",
                    "phase": self.phase})
        self._reset_match()
        self.phase = PRE

    def _set_phase(self, p: str, pts: float, wall: float, out: list[dict]) -> None:
        self.phase = p
        out.append({"type": "phase", "phase": p, "pts": pts, "wall_time": wall})

    def _phase(self, pts: float, wall: float, icon: str | None, v: int, out: list[dict]) -> None:
        prev = self.prev
        if v == 150 and icon in (None, "none"):  # 2:30 hold, before the match
            if self.phase in RANK:
                self._abort("clock_regress_to_2:30", pts, wall, out)
            if self.phase != PRE:
                self._reset_match()
                self._set_phase(PRE, pts, wall, out)
            return
        if v == 0 and self.phase == TELEOP:
            self.end_pts = pts
            ev = {"type": "match_end", "pts": pts, "wall_time": wall, "err_s": pts - prev[0] if prev else None,
                  "method": "clock_0:00", "status": "manual" if self.conflict else "ok"}
            if self.conflict:
                ev["reason"] = "start_conflict"
            s = self.start()
            ev["start_pts"] = (s[0] + s[1]) / 2 if s else None
            out.append(ev)
            self._set_phase(END, pts, wall, out)
            return
        p = ICON_PHASE.get(icon)
        if p is None or not 1 <= v <= candidates.ICON_ANCHOR[icon][2]:
            return
        if self.phase == END:  # a new match started without a 2:30 hold read
            self._reset_match()
        elif self.phase in RANK and RANK[p] < RANK[self.phase]:
            self._abort(f"clock_regress_{self.phase}_to_{p}", pts, wall, out)
        old = self.phase
        if p != old:
            if p == AUTO:
                self.robot_icon_pts = pts
            self._set_phase(p, pts, wall, out)
            if prev and prev[1] == {TRANSITION: "robot", TELEOP: "hand"}.get(p):  # a tick seen between two reads
                name = "auto_end" if p == TRANSITION else "teleop_start"
                self._set_anchor(name, prev[0] - OFFSET[name], pts - OFFSET[name], pts, wall, out)
        if p == AUTO and v <= 149 and "leave_2:30" not in self.anchors:
            if prev and prev[2] == 150:
                self._set_anchor("leave_2:30", prev[0] - 1.0, pts - 1.0, pts, wall, out)
        if self.start_sent is None and self.start() is None and not (p == AUTO and v == 150):
            lo, hi = candidates.implied_start(candidates.Read(pts, icon, v))
            self._set_anchor("coarse", lo, hi, pts, wall, out)
