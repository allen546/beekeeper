"""I3/I5 overlay votes (pure logic): identity vote and the TIP timeline. JSON-able events out.

Identity uses the frozen vote functions `identify.header_vote` and `identify.team_vote` (VOTE_MIN = 3 agreeing
reads and 80 % of the readable reads) on reads taken from `identify.FIRST_E` (2 s) after the match start, as
the lab does on keyframes. An item that cannot be decided gets status `manual` and a reason, never a guess.

TIP timeline: `tip_counter.read_tips` gives a count or None with a reason, per alliance, per read. A new
value is confirmed after CONFIRM_READS equal reads in a row (one-read flicker is not a change). The event
carries the time of the first read of the new value (`pts`) and the last read of the old value
(`prev_read_pts`); the true change lies between them, so `err_s = pts - prev_read_pts`.
"""
from __future__ import annotations

from ftc_stats.stage1 import identify

CONFIRM_READS = 2
MIN_ID_READS = 5  # reads before the first decision attempt (the lab votes on ~19 keyframes; VOTE_MIN is 3)


class TipTimeline:
    def __init__(self) -> None:
        self.value: dict[str, int | None] = {"red": None, "blue": None}
        self._last_ok: dict[str, float | None] = {"red": None, "blue": None}
        self._pending: dict[str, list] = {}  # side -> [value, first_pts, first_wall, n]
        self._unread: dict[str, str | None] = {"red": None, "blue": None}
        self.changes: list[dict] = []

    def update(self, side: str, value: int | None, reason: str | None, pts: float, wall: float) -> list[dict]:
        out: list[dict] = []
        if value is None:
            if self._unread[side] != reason:
                self._unread[side] = reason
                out.append({"type": "tip_unread", "side": side, "reason": reason or "unknown", "pts": pts,
                            "wall_time": wall, "last_count": self.value[side]})
            return out
        self._unread[side] = None
        if value == self.value[side]:
            self._pending.pop(side, None)
            self._last_ok[side] = pts
            return out
        pend = self._pending.get(side)
        if pend is None or pend[0] != value:
            pend = self._pending[side] = [value, pts, wall, 0]
        pend[3] += 1
        if pend[3] >= CONFIRM_READS:
            prev, prev_pts = self.value[side], self._last_ok[side]
            self.value[side] = value
            self._last_ok[side] = pts
            del self._pending[side]
            ev = {"type": "tip", "side": side, "count": value, "prev": prev, "pts": pend[1], "wall_time": pend[2],
                  "prev_read_pts": prev_pts, "err_s": None if prev_pts is None else pend[1] - prev_pts,
                  "confirmed_at_pts": pts, "initial": prev is None, "decrease": prev is not None and value < prev}
            self.changes.append(ev)
            out.append(ev)
        return out


class IdentityVoter:
    def __init__(self) -> None:
        self.headers: list = []
        self.teams: list[dict] = []
        self.done = False

    def add(self, header_read, team_read: dict) -> None:
        self.headers.append(header_read)
        self.teams.append(team_read)

    def decide(self, pts: float, wall: float, final: bool) -> dict | None:
        """The identity event once both items are decided (or `final`: undecided items become manual)."""
        if self.done or (len(self.headers) < MIN_ID_READS and not final):
            return None
        h = identify.header_vote(self.headers)
        teams, tst = identify.team_vote(self.teams)
        h_ok = h["status"] == "id"
        if not (final or (h["status"] in ("id", "unknown") and teams is not None)):  # decided: a named match or a text of no known form
            return None
        self.done = True
        if h_ok:
            header = {"status": "ok", "kind": h["kind"], "number": h["number"], "label": identify.suffix(h["kind"], h["number"])}
        else:
            header = {"status": "manual", "reason": f"header_{h['status']}", "detail": {k: v for k, v in h.items() if k != "status"}}
        tm = ({"status": "ok", **teams, "votes": tst} if teams is not None
              else {"status": "manual", "reason": "teams_unread_or_disagree", "detail": tst})
        ok = h_ok and teams is not None
        return {"type": "identity", "pts": pts, "wall_time": wall, "status": "ok" if ok else "manual",
                "reads": len(self.headers), "header": header, "teams": tm}
