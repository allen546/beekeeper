"""Identity reader and gate. Golden: CNHAQ1-Q003 bar at clip t=39.5 s (raw 082505_004.ts), values
read by Claude from the image on 2026-11-30 and equal to FTCScout (teams; autoPoints 31-48)."""
from pathlib import Path

import numpy as np
from PIL import Image

from ftc_stats.stage1 import locate, overlay_id, verify
from ftc_stats.stage1.clock import ClockReader

BAR = np.asarray(Image.open(Path("tests/data/cnhaq1_q003_bar_t39.5.png")).convert("RGB"))
WANT = {"red_teams": ["37505", "19419"], "blue_teams": ["16093", "24255"], "red_score": 31, "blue_score": 48}


def box():
    b = locate.find_clock_box(BAR)
    assert b is not None
    return b


def test_golden_bar_reads_teams_and_auto_score():
    assert overlay_id.read_bar(BAR, box(), ClockReader()) == WANT


def test_smudged_digit_never_reads_exact():
    """A digit wiped in the middle gives a fragment or a different number, never FTCScout's number:
    either a conflict (reject) or no exact read (flag team_reads_none)."""
    f = BAR.copy()
    sb = overlay_id.side_boxes(f, box())
    x0 = sb["red_team"][0]
    f[5:60, x0 + 70:x0 + 80] = 255  # wipe the middle of a digit in the upper red number
    out = overlay_id.read_bar(f, box(), ClockReader())
    assert verify.alliance_agreement(out["red_teams"], sorted(WANT["red_teams"])) != "exact"
    g = verify.check_identity([dict(out, t=float(k)) for k in range(4)], (19419, 37505), (16093, 24255), None)
    assert g.stats["team_reads_ok"] == 0 and (not g.passed or g.flags == ["team_reads_none"])


def test_gate_passes_true_match_and_rejects_others():
    r = {"t": 0.0, **WANT}
    reads = [dict(r, t=float(k)) for k in range(4)]
    assert verify.check_identity(reads, (19419, 37505), (16093, 24255), (31, 48)).passed
    assert not verify.check_identity(reads, (19419, 37506), (16093, 24255), None).passed  # one team off
    assert not verify.check_identity(reads, (16093, 24255), (19419, 37505), None).passed  # alliances swapped


def test_one_exact_read_is_clean_none_is_a_flag():
    blank = {"t": 0.0, "red_teams": None, "blue_teams": None, "red_score": None, "blue_score": None}
    one = [dict(blank), dict(blank), dict(blank), {"t": 3.0, **WANT}]
    g = verify.check_identity(one, (19419, 37505), (16093, 24255), None)
    assert g.passed and not g.flags and g.stats["team_reads_ok"] == 1
    g = verify.check_identity([dict(blank)] * 4, (19419, 37505), (16093, 24255), None)
    assert g.passed and g.flags == ["team_reads_none"]


def test_auto_score_is_recorded_not_gated():
    reads = [{"t": float(k), **dict(WANT, blue_score=53)} for k in range(4)]
    g = verify.check_identity(reads, (19419, 37505), (16093, 24255), (31, 48))
    assert g.passed and g.stats["auto_score_agrees"] is False


def _bar(name):
    f = np.asarray(Image.open(Path("tests/data") / name).convert("RGB"))
    b = locate.find_clock_box(f)
    assert b is not None
    return overlay_id.read_bar(f, b, ClockReader())


def test_logo_beside_digits_does_not_block_the_number():
    """AUWAQ-Q005 at clip t=40.6 s (top 200 rows of the 1280x720 canvas): team 15210's dark logo
    sits 13 px right of the digits. An earlier neighbour rule made it unreadable on every frame
    (false reject of Q001 and Q005). Teams = FTCScout, matching the image as read by Claude."""
    out = _bar("auwaq_q005_bar_t40.6.png")
    assert out["red_teams"] == ["18611", "15215"] and out["blue_teams"] == ["19584", "15210"]


def test_score_digit_on_the_mid_row_and_left_logos():
    """USMISCM3-Q002 at clip t=40 s (rows 520-720): the mid row of the red panel crosses the white
    score '3' (a one-row panel walk stopped there), and a logo left of 10645 has a stroke read as
    '1'. Teams = FTCScout Q002, matching the image as read by Claude."""
    out = _bar("usmiscm3_q002_bar_t40.png")
    assert out["red_teams"] == ["8511", "10645"] and out["blue_teams"] == ["26606", "11617"]


def test_yellow_card_team_box():
    """USMISCM3-Q016 at clip t=41 s (rows 520-720): blue 26266's box is yellow (team carries a yellow
    card). Teams = FTCScout Q016, matching the image as read by Claude."""
    out = _bar("usmiscm3_q016_bar_t41.png")
    assert out["red_teams"] == ["11618", "11729"] and out["blue_teams"] == ["26266", "8511"]


def test_missed_leading_digit_is_a_fragment_and_the_gate_ignores_it():
    """CAONNYQ-Q019 at clip t=39.97 s: the leading '1' of red 16424 is not read (logo beside it),
    giving '6424'. Fixture = rows 520-720 of the 1280x720 canvas (bar at the bottom here).
    The gate must neither count nor reject this read."""
    out = _bar("caonnyq_q019_bar_t39.97.png")
    assert out["red_teams"] == ["6424", "27449"] and out["blue_teams"] == ["18809", "35858"]
    exact = dict(out, red_teams=["16424", "27449"])
    reads = [dict(out, t=0.0)] + [dict(exact, t=float(k)) for k in (1, 2, 3)]
    g = verify.check_identity(reads, (16424, 27449), (18809, 35858), None)
    assert g.passed and g.stats["team_reads_ok"] == 3 and g.stats["team_reads_fragment"] == 1


def test_fragments_alone_are_no_evidence():
    frag = {"red_teams": ["6424", "27449"], "blue_teams": ["18809", "35858"], "red_score": None, "blue_score": None}
    g = verify.check_identity([dict(frag, t=float(k)) for k in range(4)], (16424, 27449), (18809, 35858), None)
    assert g.passed and g.flags == ["team_reads_none"] and g.stats["team_reads_ok"] == 0


def test_non_fragments_conflict():
    """A number that is not FTCScout's or a contiguous piece of it rejects the clip: an extra digit
    (logo read as a digit), a different digit, a non-contiguous piece, a piece of the other alliance."""
    good = {"red_teams": ["16424", "27449"], "blue_teams": ["18809", "35858"], "red_score": None, "blue_score": None}
    for red in (["164241", "27449"], ["16425", "27449"], ["1624", "27449"], ["8809", "27449"]):
        reads = [dict(good, t=float(k)) for k in range(3)] + [dict(good, red_teams=red, t=3.0)]
        g = verify.check_identity(reads, (16424, 27449), (18809, 35858), None)
        assert not g.passed and any(x.startswith("teams_differ") for x in g.reasons), red
