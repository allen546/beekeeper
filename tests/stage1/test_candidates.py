import math

from ftc_stats.stage1.candidates import MatchCandidate, Read, coverage, group, implied_start


def display(e: float) -> tuple[str, int] | None:
    """What the overlay shows at elapsed time e (clock rounds up). None before start / after end."""
    if 0 <= e < 30:
        return "robot", math.ceil(150 - e) if e > 0 else 150
    if 30 <= e < 38:
        return "hand", math.ceil(38 - e) if e > 30 else 8
    if 38 <= e < 158:
        return "gamepad", math.ceil(158 - e) if e > 38 else 120
    return None


def reads_for(start: float, t0: float, t1: float, step: float, jitter: float = 0.0):
    out, t = [], t0
    while t < t1:
        d = display(t - start)
        out.append(Read(t, d[0], d[1]) if d else Read(t, "none", 0))
        t += step
    return out


def test_display_rule_matches_measurements():
    # CNSHQ1 Q8: start 2098.322 -> first 0:08 at +30.000, TELEOP 2:00 at +38.000, 1:59 at +39.000
    assert display(29.99) == ("robot", 121)  # 2:01
    assert display(30.0) == ("hand", 8)
    assert display(37.99) == ("hand", 1)
    assert display(38.0) == ("gamepad", 120)
    assert display(39.0) == ("gamepad", 119)


def test_every_read_interval_contains_true_start():
    start = 1000.123
    for r in reads_for(start, 990, 1170, 0.37):
        iv = implied_start(r)
        if iv:
            assert iv[0] < start <= iv[1] + 1e-9, r


def test_keyframe_reads_give_start_within_a_second_and_full_coverage():
    start = 381.134
    cands, dropped = group("f", reads_for(start, 0, 1800, 8.333))
    assert len(cands) == 1
    c = cands[0]
    assert c.start_lo < start <= c.start_hi + 1e-9 and c.start_hi - c.start_lo <= 1.0
    assert coverage(c, c.start_est, c.start_est + 158.0, (0.0, 1800.0), 1.0, 2.5) == "full"


def test_three_matches_and_a_misread():
    starts = [381.134, 824.1, 1460.734]
    reads = []
    for s in starts:
        reads += reads_for(s, s - 60, s + 200, 8.333)
    reads.append(Read(600.0, "gamepad", 77))  # isolated misread
    cands, dropped = group("f", sorted(reads, key=lambda r: r.t))
    assert len(cands) == 3 and dropped["isolated_reads"] == 1
    for c, s in zip(cands, starts):
        assert c.start_lo < s <= c.start_hi + 1e-9


def test_partial_match_at_file_start_is_kept_as_partial():
    start = -50.0  # file starts 50 s into the match
    cands, _ = group("f", reads_for(start, 0, 300, 5.0))
    assert len(cands) == 1 and coverage(cands[0], cands[0].start_est, cands[0].start_est + 158.0, (0.0, 300.0), 1.0, 2.5) == "partial"
    assert cands[0].start_lo < start <= cands[0].start_hi


def test_short_run_dropped():
    start = 100.0
    cands, dropped = group("f", reads_for(start, 150, 157, 2.0))  # only 7 s of reads near the end
    assert cands == [] and dropped["short_run_le_8s"] == 1


def test_preview_countdown_without_icon_is_ignored():
    reads = [Read(t, "none", 151 - int(t)) for t in range(0, 140, 5)]
    cands, _ = group("f", reads)
    assert cands == []


# --- coverage rule: the match window must lie inside the file ---


def _cand(e_min, e_max):
    return MatchCandidate("f", 0.0, 1.0, e_min, e_max, 20)


def test_coverage_q027_start_before_file_is_partial():
    # CNSHQ2-Q027 (r6 index): e_min 7.5, e_max 156.5, raw_start_s -7.638; file p3 starts at 0
    assert coverage(_cand(7.5, 156.5), -7.638, -7.638 + 158.0, (0.0, 3000.0), 1.0, 2.5) == "partial"


def test_coverage_end_past_file_end_is_partial():
    assert coverage(_cand(7.5, 156.5), 2900.0, 3058.0, (0.0, 3000.0), 1.0, 2.5) == "partial"
    assert coverage(_cand(7.5, 156.5), 2839.6, 2997.6, (0.0, 3000.0), 1.0, 2.5) == "partial"  # 2997.6 + 2.5 > 3000


def test_coverage_normal_full_and_unknown_is_partial():
    assert coverage(_cand(7.5, 156.5), 100.0, 258.0, (0.0, 3000.0), 1.0, 2.5) == "full"
    assert coverage(_cand(30.0, 156.5), 100.0, 258.0, (0.0, 3000.0), 1.0, 2.5) == "partial"  # clock reads too late
    assert coverage(_cand(7.5, 156.5), None, 258.0, (0.0, 3000.0), 1.0, 2.5) == "partial"
    assert coverage(_cand(7.5, 156.5), 100.0, 258.0, None, 1.0, 2.5) == "partial"
