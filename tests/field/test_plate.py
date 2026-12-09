"""Plate module: the bar band is located per frame; band rows are overwritten; too few keyframes raise."""
import numpy as np
import pytest

from ftc_stats.field.plate import fill_band, locate_band

RED, BLUE, WHITE, INK = (220, 25, 30), (0, 95, 170), (240, 240, 240), (20, 20, 20)


def frame_with_bar(y, h=120):
    f = np.full((720, 1280, 3), 90, np.uint8)
    f[y:y + h, 452:572] = RED
    f[y:y + h, 708:828] = BLUE
    f[y:y + h, 572:708] = WHITE
    f[y + h // 2:y + h // 2 + h // 3, 590:690] = INK
    return f


def test_locate_band_top_and_bottom(P):
    top = np.stack([frame_with_bar(50)] * 3)
    assert locate_band(top, P) == ((0, 170), 3, None)
    bot = np.stack([frame_with_bar(600)] * 3)
    assert locate_band(bot, P) == ((545, 720), 3, None)


def test_locate_band_reports_missing_and_inconsistent_bars(P):
    none = np.full((2, 720, 1280, 3), 90, np.uint8)
    band, n, reason = locate_band(none, P)
    assert band is None and n == 0 and "not found" in reason
    mixed = np.stack([frame_with_bar(50), frame_with_bar(600)])
    band, n, reason = locate_band(mixed, P)
    assert band is None and "differ" in reason


def test_fill_band_replaces_rows_with_the_nearest_outside_row():
    img = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    top = fill_band(img, (0, 170))
    assert (top[:170] == img[170]).all() and (top[170:] == img[170:]).all()
    bot = fill_band(img, (600, 720))
    assert (bot[600:] == img[599]).all() and (bot[:600] == img[:600]).all()
    with pytest.raises(ValueError):
        fill_band(img, (300, 400))


def test_make_plate_from_a_video_with_the_bar_at_the_bottom(P, tmp_path, monkeypatch):
    """End to end through stage1 video.decode (keyframes only): median removes a moving block, band located at the bottom."""
    import subprocess

    from ftc_stats.field.plate import make_plate

    n = 60
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", "10", "-i", "-",
           "-c:v", "libx264", "-g", "5", "-pix_fmt", "yuv420p", "-crf", "10", str(tmp_path / "c.mp4")]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n):
        f = frame_with_bar(600)
        f[200:300, 20 * i:20 * i + 100] = (255, 255, 0)  # robot: moves 20 px per frame, never twice over the same spot at keyframes
        pr.stdin.write(f.tobytes())
    pr.stdin.close()
    assert pr.wait() == 0
    monkeypatch.setenv("FTC_RAW_ROOT", str(tmp_path))
    pl = make_plate("c.mp4", P)
    assert pl.band == (545, 720) and pl.n_frames >= 5 and pl.n_bar == pl.n_frames
    assert abs(int(pl.bgr[250, 640, 0]) - 90) < 12  # background grey (BGR), not the moving block
    assert (pl.bgr[600:] == pl.bgr[599]).all()  # band rows filled
    with pytest.raises(RuntimeError, match="keyframes"):
        make_plate("c.mp4", P, min_frames=10_000)
