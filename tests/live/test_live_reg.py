"""Live registration: route (a) last good, route (b) plate from early frames, manual when neither passes."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from beekeeper.frames import FrameSource
from beekeeper.live_reg import corner_error, plate_from_frames, register_live
from ftc_stats.field import params as field_params
from live_common import MS, TS, load, need_golden


def test_corner_error_zero_and_known_shift():
    H = np.eye(3)
    assert corner_error(H, H)["corner_px_max"] == 0.0
    H2 = H.copy()
    H2[0, 2] += 0.5
    assert corner_error(H, H2)["corner_in_max"] > 0.0


def test_too_few_plate_frames_is_manual():
    r = register_live([np.zeros((720, 1280, 3), np.uint8)] * 3, "CNHAQ1", field_params.load_params())
    assert r["status"] == "manual" and "plate frames" in r["reason"] and r["H"] is None


def test_blank_plate_is_manual_not_a_guess():
    r = register_live([np.zeros((720, 1280, 3), np.uint8)] * 8, "CNHAQ1", field_params.load_params())
    assert r["status"] == "manual" and r["H"] is None and r["reason"]


@need_golden
def test_last_good_registration_used_and_bad_one_refused():
    reg = load("field.json")
    r = register_live([], "CNHAQ1", field_params.load_params(), last_reg=reg)
    assert r["status"] == "ok" and r["live_source"] == "last_good" and r["H"] == reg["H"]
    bad = copy.deepcopy(reg)
    bad["H"] = np.eye(3).tolist()
    r2 = register_live([], "CNHAQ1", field_params.load_params(), last_reg=bad)
    assert r2["status"] == "manual" and "geometry check" in r2["reason"]


@need_golden
def test_plate_route_matches_batch_h_on_golden():
    """Plate from the 8 s before match start and the 12 s after (one frame per 0.5 s) vs the batch H (whole-match plate)."""
    frames, last = [], -9.0
    for fr in FrameSource(TS, lambda: True, fps=12.5, start_pts=MS - 8.0, end_pts=MS + 12.0):
        if fr.pts - last >= 0.5 - 1e-6:
            frames.append(fr.bgr)
            last = fr.pts
    reg = register_live(frames, "CNHAQ1", field_params.load_params())
    assert reg["status"] == "ok", reg.get("reason")
    err = corner_error(reg["H"], load("field.json")["H"])
    print("corner error vs batch H", err)
    assert err["corner_in_max"] < 1.0 and err["corner_px_max"] < 10.0
    # fault case: a shifted H must fail the same bound
    bad = np.array(reg["H"])
    bad[0, 2] += 8.0
    e2 = corner_error(bad, load("field.json")["H"])
    assert not (e2["corner_in_max"] < 1.0 and e2["corner_px_max"] < 10.0)
