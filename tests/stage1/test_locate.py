"""Locator on synthetic bars: any position and scale is found; look-alikes without panels are not."""
import numpy as np
import pytest

from ftc_stats.stage1 import locate

RED, BLUE, WHITE, INK = (220, 25, 30), (0, 95, 170), (240, 240, 240), (20, 20, 20)


def canvas():
    return np.full((720, 1280, 3), 90, np.uint8)  # grey field


def draw_bar(f, x, y, w, h, panel=120, red=True, blue=True, digits=True):
    if red:
        f[y:y + h, x - panel:x] = RED
    if blue:
        f[y:y + h, x + w:x + w + panel] = BLUE
    f[y:y + h, x:x + w] = WHITE
    if digits:  # bold dark text occupying ~75 % of some rows
        f[y + h // 2:y + h // 2 + h // 3, x + w // 8:x + w * 7 // 8] = INK
    return f


@pytest.mark.parametrize("x,y,w,h", [(572, 50, 136, 118), (572, 600, 136, 120), (200, 300, 90, 60), (900, 10, 240, 200)])
def test_finds_bar_anywhere(x, y, w, h):
    b = locate.find_clock_box(draw_bar(canvas(), x, y, w, h))
    assert b is not None
    assert abs(b.x - x) <= 4 and abs(b.y - y) <= 2 and abs(b.w - w) <= 4 and abs(b.h - h) <= 3


def test_score_digit_breaking_one_panel_keeps_full_height():
    f = draw_bar(canvas(), 572, 50, 136, 118)
    f[100:150, 572 - 20:572] = WHITE  # white score digit touching the box on the red side
    b = locate.find_clock_box(f)
    assert b is not None and abs(b.h - 118) <= 3


@pytest.mark.parametrize("red,blue", [(False, False), (True, False), (False, True)])
def test_no_box_without_both_panels(red, blue):
    assert locate.find_clock_box(draw_bar(canvas(), 572, 50, 136, 118, red=red, blue=blue)) is None


def test_no_box_on_empty_frame():
    assert locate.find_clock_box(canvas()) is None


def test_calibrate_keeps_every_supported_layout_and_reports_the_rest():
    top, bot, odd = locate.Box(136, 118, 572, 50), locate.Box(136, 120, 572, 600), locate.Box(100, 60, 10, 10)
    cal = locate.calibrate([top] * 10 + [bot] * 4 + [odd] * 2 + [None] * 5)
    assert [(b["y"], b["support"]) for b in cal["boxes"]] == [(50, 10), (600, 4)]
    assert cal["unused_groups"][0]["support"] == 2 and cal["status"] == "ok"
    assert locate.calibrate([None, None])["status"] == "manual"


def test_bar_at_rejects_box_elsewhere():
    box = locate.Box(136, 118, 572, 50)
    st, x_in = locate.strip(box)
    f = draw_bar(canvas(), 572, 50, 136, 118)
    strip = f[st.y:st.y + st.h, st.x:st.x + st.w]
    assert locate.bar_at(strip, box, x_in)
    shifted = draw_bar(canvas(), 520, 50, 136, 118)[st.y:st.y + st.h, st.x:st.x + st.w]
    assert not locate.bar_at(shifted, box, x_in)
