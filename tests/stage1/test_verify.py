"""Clip gates: a true match passes; each injected fault fails at least one gate."""
import numpy as np
import pytest

from ftc_stats.stage1 import verify

FPS = 30.0
START = 6.5


def clean(n_pre=60, n_post=60):
    pts = START + (np.arange(-n_pre, int(158 * FPS) + n_post) + 0.5) / FPS
    reads = []
    for t in pts:
        x = verify.expected(t - START)
        reads.append(x if x is not None else ("none", 150))
    return pts, reads


def run(pts, reads, **kw):
    return verify.check_trace(pts, reads, START, FPS, **kw)


def test_clean_match_passes():
    r = run(*clean(), bar=[True] * 1000)
    assert r.passed, r.reasons


def test_start_off_by_one_second_fails():
    pts, reads = clean()
    assert not verify.check_trace(pts, reads, START + 1.0, FPS).passed


def test_start_off_by_half_second_fails():
    pts, reads = clean()
    r = verify.check_trace(pts, reads, START + 0.5, FPS)
    assert not r.passed and any(x.startswith("wrong_clock") for x in r.reasons)


def test_start_off_by_tenth_second_passes():  # sub-second jitter is not an error for scouting
    pts, reads = clean()
    assert verify.check_trace(pts, reads, START + 0.1, FPS).passed


def test_sampled_reads_still_catch_a_frozen_clip():
    pts, reads = clean()
    reads = [r if k % verify.READ_EVERY == 0 else None for k, r in enumerate(reads)]
    assert run(pts, reads).passed
    i = int((START + 60) * FPS)
    reads[i:i + 90] = [reads[i - i % 3]] * 90
    assert not run(pts, reads).passed


def test_frozen_video_fails():
    pts, reads = clean()
    i = int((START + 60) * FPS)
    reads[i:i + 90] = [reads[i]] * 90  # 3 s of a repeated frame
    assert not run(pts, reads).passed


def _stall(reads, at_s, stall_s, lag_s):
    """Whole-frame stall at `at_s` for `stall_s`, then the stream continues `lag_s` behind."""
    out = list(reads)
    i, n, d = int((START + at_s) * FPS), int(stall_s * FPS), int(lag_s * FPS)
    out[i:i + n] = [reads[i]] * n
    out[i + n:] = reads[i + n - d:len(reads) - d]
    return out


def test_stall_then_late_by_under_a_second_passes_and_is_recorded():
    """USMISCM3 kind B (Q003: 14 shown at e=154.0 when 13 is due; Q001 0.3-0.5 s late at 160 s)."""
    pts, reads = clean()
    r = run(pts, _stall(reads, 150, 0.9, 0.8))
    assert r.passed, r.reasons
    assert r.stats["late_reads"] > 0 and r.stats["late_intervals"][0][0] >= 150


def test_pre_match_zero_just_after_start_is_late_not_wrong():
    """USMISCM3-Q012: the clock still showed the pre-match 0:00 at e=0.003 and 0.1 (start residual 0.03 s)."""
    pts, reads = clean()
    i = 60  # clean(): n_pre=60 frames before the start
    reads[i:i + 4] = [("none", 0)] * 4
    r = run(pts, reads)
    assert r.passed and r.stats["late_reads"] == 4
    reads[i + 60:i + 64] = [("none", 0)] * 4  # 0:00 two seconds into the match is wrong
    assert not run(pts, reads).passed


def test_stall_then_late_by_two_seconds_fails():
    pts, reads = clean()
    r = run(pts, _stall(reads, 100, 2.0, 2.0))
    assert not r.passed and any(x.startswith("wrong_clock") for x in r.reasons)


def test_clock_ahead_fails_even_by_half_a_second():
    pts, reads = clean()
    i = int((START + 100) * FPS)
    reads = reads[:i] + reads[i + 15:] + reads[-15:]  # 0.5 s of content skipped: clock runs ahead
    assert not run(pts, reads).passed


def test_dropped_second_fails():
    pts, reads = clean()
    i = int((START + 80) * FPS)
    pts = np.r_[pts[:i], pts[i + 30:]]
    reads = reads[:i] + reads[i + 30:]
    r = run(pts, reads)
    assert not r.passed and any(x.startswith("pts_gap") for x in r.reasons)


def test_spliced_segment_from_other_time_fails():
    pts, reads = clean()
    i = int((START + 100) * FPS)
    reads[i:i + 150] = reads[i - 600:i - 450]  # 5 s replayed from 20 s earlier, timestamps continuous
    assert not run(pts, reads).passed


def test_cutaway_without_overlay_fails():
    pts, reads = clean()
    i = int((START + 50) * FPS)
    reads[i:i + 60] = [(None, None)] * 60  # 2 s with no readable clock
    bar = [True] * 1000
    bar[100:106] = [False] * 6  # 6 samples x 15 frames = 3 s
    r = run(pts, reads, bar=bar)
    assert not r.passed and any(x.startswith("unreadable_run") for x in r.reasons)
    assert any(x.startswith("bar_missing_run") for x in r.reasons)


def test_wrong_icon_fails():
    pts, reads = clean()
    i = int((START + 10) * FPS)
    reads[i] = ("gamepad", reads[i][1])
    assert not run(pts, reads).passed


def test_short_unreadable_blip_and_unknown_icon_pass():
    pts, reads = clean()
    i = int((START + 70) * FPS)
    reads[i:i + 3] = [(None, None)] * 3
    reads[i + 10] = (None, reads[i + 10][1])
    assert run(pts, reads).passed


def test_overlay_fade_in_at_start_passes_but_not_later():
    """CNSHQ1-Q003: clock unreadable and bar missing for ~1.4 s after the start (intro screen fades
    into the match bar). Allowed in the first START_GRACE_S only."""
    pts, reads = clean()
    i = 60  # clean(): match start
    reads[i:i + 42] = [(None, None)] * 42  # 1.4 s
    bar = [True] * 1000
    bar[0:3] = [False] * 3  # 3 samples x 15 frames = 1.5 s
    assert run(pts, reads, bar=bar).passed
    pts, reads = clean()
    j = i + int(20 * FPS)
    reads[j:j + 42] = [(None, None)] * 42
    bar = [True] * 1000
    bar[40:43] = [False] * 3
    r = run(pts, reads, bar=bar)
    assert not r.passed and any(x.startswith("unreadable_run") for x in r.reasons)
    assert any(x.startswith("bar_missing_run") for x in r.reasons)


def test_wrong_value_in_start_grace_still_fails():
    pts, reads = clean()
    reads[60 + 30] = ("robot", 140)
    assert not run(pts, reads).passed


def test_truncated_clip_fails():
    pts, reads = clean(n_post=-90)
    r = run(pts, reads)
    assert not r.passed and any(x.startswith("window_not_covered") for x in r.reasons)


def test_decode_errors_fail():
    assert not run(*clean(), decode_errors=["[h264] error while decoding MB"]).passed


@pytest.mark.parametrize("e,want", [(0.0, ("robot", 150)), (29.99, ("robot", 121)), (30.0, ("hand", 8)),
                                    (37.99, ("hand", 1)), (38.0, ("gamepad", 120)), (157.99, ("gamepad", 1)),
                                    (158.0, (None, 0))])
def test_expected_matches_measured_rule(e, want):
    assert verify.expected(e) == want


# field-content gate -------------------------------------------------------------------------
def _field(n_s=160, fps=30.0, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(60, 160, (40, 64)).astype(np.float32)
    base[:, ::8] = 230  # fixed field structure (lines)
    pts = START + (np.arange(int(n_s * fps)) + 0.5) / fps
    frames = [base + rng.normal(0, 3, base.shape).astype(np.float32) for _ in pts]
    return pts, frames


def _check(pts, frames):
    lum = np.array([f.mean() for f in frames])
    diff = np.array([np.nan] + [np.abs(a - b).mean() for a, b in zip(frames[1:], frames[:-1])])
    samp = list(range(0, len(frames), verify.FIELD_SAMPLE_EVERY))
    return verify.check_field(pts, lum, diff, [frames[k] for k in samp], [pts[k] for k in samp], START, FPS)


def test_field_live_passes():
    assert _check(*_field()).passed


def test_field_black_frozen_cutaway_fail():
    pts, fr = _field()
    i = int(50 * FPS)
    black = fr[:i] + [f * 0 + 2 for f in fr[i:i + 60]] + fr[i + 60:]
    assert any(r.startswith("field_black") for r in _check(pts, black).reasons)
    frozen = fr[:i] + [fr[i]] * 90 + fr[i + 90:]  # 3 s > MAX_FROZEN_S
    assert any(r.startswith("field_frozen") for r in _check(pts, frozen).reasons)
    other = np.random.default_rng(9).uniform(0, 255, fr[0].shape).astype(np.float32)
    cut = fr[:i] + [other + np.random.default_rng(k).normal(0, 3, other.shape).astype(np.float32) for k in range(150)] + fr[i + 150:]
    assert any(r.startswith("field_cutaway") for r in _check(pts, cut).reasons)


def test_field_stall_up_to_limit_passes_and_is_recorded():
    """USMISCM3 kind A: field frozen 0.6-1.3 s while the overlay keeps time, then the picture jumps."""
    pts, fr = _field()
    i = int(70 * FPS)
    fr = fr[:i] + [fr[i]] * 45 + fr[i + 45:]  # 1.5 s
    g = _check(pts, fr)
    assert g.passed and len(g.stats["frozen_runs"]) == 1 and abs(g.stats["frozen_runs"][0][1] - 1.5) < 0.1


def test_field_short_glitch_passes():
    pts, fr = _field()
    i = int(70 * FPS)
    fr = fr[:i] + [fr[i]] * 15 + fr[i + 15:]  # 0.5 s repeated frame
    assert _check(pts, fr).passed
