"""HIVE TIP counter reader. Golden bar strips (1280x120, bar rows of the 1280x720 canvas); values read
by Claude from the images on 2026-12-02 (not checked by Allen):
  cnshq2_q009_bar_t25   AUTO layout              red 1, blue 1   (store clip CNSHQ2-Q009, match t=25 s)
  cnshq2_q009_bar_t156  '/7' and check mark      red 4, blue 7   (CNSHQ2-Q009, t=156 s)
  cnhaq1_q005_bar_t156  check mark, single digit red 9, blue 0   (CNHAQ1-Q005, t=156 s)
  cnshq2_q011_bar_end   two digits               red 10, blue 5  (archive 2026-11-15_CNSHQ2_Q011.mp4, clock 0:02)
These strips were used to build the reader (design set, not held-out evidence)."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ftc_stats.stage1 import locate
from ftc_stats.stage1.clock import ClockReader
from ftc_stats.stage1.tip_counter import is_tip_box, read_tips, white_blocks

GOLDEN = {
    "cnshq2_q009_bar_t25": (1, 1),
    "cnshq2_q009_bar_t156": (4, 7),
    "cnhaq1_q005_bar_t156": (9, 0),
    "cnshq2_q011_bar_end": (10, 5),
}


def load(name):
    f = np.asarray(Image.open(Path(f"tests/data/{name}.png")).convert("RGB")).copy()
    b = locate.find_clock_box(f)
    assert b is not None
    return f, b


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_golden_counts(name):
    f, b = load(name)
    out = read_tips(f, b, ClockReader())
    assert (out["red"], out["blue"]) == GOLDEN[name]


def tip_box(f, b, side):
    ks = [k for k in white_blocks(f, b) if is_tip_box(k)]
    return [k for k in ks if (k["x"][1] <= b.x if side == "red" else k["x"][0] >= b.x + b.w)][0]


def test_smudged_one_in_ten_is_none_not_zero():
    """Wipe the lower half of the '1' in red '10'. read_number would return '0' (longest sure run)."""
    f, b = load("cnshq2_q011_bar_end")
    k = tip_box(f, b, "red")
    (x0, x1), (y0, y1) = k["x"], k["y"]
    box = f[b.y + y0:b.y + y1, x0:x1]
    ink = box.mean(2) < 110
    cols = np.nonzero(ink.any(0))[0]
    first_digit_end = cols[np.nonzero(np.diff(cols) > 1)[0][0]] + 1  # end of the '1' run
    mid = (y1 - y0) // 2
    box[mid:, cols[0]:first_digit_end] = 255
    out = read_tips(f, b, ClockReader())
    assert out["red"] is None and out["red_reason"] is not None
    assert out["blue"] == 5


def test_missing_box_is_none_with_reason():
    """Paint the blue TIP box in the blue panel colour: the side reads None, the other side still reads."""
    f, b = load("cnshq2_q009_bar_t156")
    k = tip_box(f, b, "blue")
    (x0, x1), (y0, y1) = k["x"], k["y"]
    f[b.y + y0:b.y + y1, x0:x1] = (20, 80, 180)
    out = read_tips(f, b, ClockReader())
    assert out["blue"] is None and out["blue_reason"] == "0_boxes"
    assert out["red"] == 4
