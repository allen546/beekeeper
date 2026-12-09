"""Header reader on real strips (tests/data/header). Labels: Q/S from FTCScout time links; P04 and
'Test Match 1' read by Claude from the image (2026-11-30). CAONNYQ, CNHAQ1 and USCALAESS3 are not
template train events (data/splits.json); USCALAESS3 strips were used to set DIGIT_MIN_NCC."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ftc_stats.stage1 import header

D = Path("tests/data/header")
R = header.HeaderReader()


def strip(name):
    return np.asarray(Image.open(D / name).convert("RGB"))[-header.HEADER_H:]


@pytest.mark.parametrize("name,want", [
    ("CAONNYQ-Q019_e60.png", ("Q", 19)),   # overlay at the bottom
    ("CNHAQ1-Q023_e60.png", ("Q", 23)),
    ("USCALAESS3-Q010_e60.png", ("Q", 10)),  # the '8' of "of 18" is unread: M is not needed
    ("AUWAQ-S05_e60.png", ("S", 5)),
    ("CNSHQ1-P04_raw.png", ("P", 4))])
def test_golden_headers(name, want):
    r = R.read(strip(name))
    assert (r.kind, r.number) == want, r.text


def test_test_match_is_not_a_match_id():
    r = R.read(strip("USCALAESS3-test_match_raw.png"))
    assert r.kind is None and r.text  # readable text in no known form -> identify makes it manual


def test_wiped_number_gives_no_id():
    s = strip("CNHAQ1-Q023_e60.png").copy()
    ink = header.text_ink(s)
    toks = header.tokens(ink)
    x0 = header.TEXT_X[0] + toks[1][0][0]  # the token after "Qualification": the match number
    s[:, x0:x0 + 26] = 0
    r = R.read(s)
    assert r.kind is None or r.number != 23


def test_changed_digit_is_not_read_as_the_original():
    """Paste the '3' of "of 35" over the '2' of "23": the read must not stay 23."""
    s = strip("CNHAQ1-Q023_e60.png").copy()
    ink = header.text_ink(s)
    runs = [r for t in header.tokens(ink) for r in t]
    num = [r for t in header.tokens(ink)[1:2] for r in t]  # runs of "23"
    three = runs[-2]  # '3' of "35"
    src = s[:, header.TEXT_X[0] + three[0]:header.TEXT_X[0] + three[1]].copy()
    dst0 = header.TEXT_X[0] + num[0][0]
    s[:, dst0:dst0 + (num[0][1] - num[0][0])] = 0
    s[:, dst0:dst0 + src.shape[1]] = src
    r = R.read(s)
    assert r.number != 23 and (r.kind is None or r.number == 33), r.text
