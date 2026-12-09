"""Live detection equals the frozen batch detection (det.json, people.json) on the golden clip."""
from __future__ import annotations

import copy
import itertools

import numpy as np
import pytest

from beekeeper.frames import FrameSource
from beekeeper.live_detect import LiveDetector, det_equal
from ftc_stats.track.detect import load_detector
from live_common import MS, REPO, SHIFT, TS, load, need_golden

N = 40  # frames; the full 1616-frame equality is in test_golden_full.py (run folder)


@pytest.fixture(scope="module")
def setup():
    from ultralytics import YOLO
    reg = load("field.json")
    frames = list(itertools.islice(FrameSource(TS, lambda: True, fps=12.5, start_pts=MS - 1.0), N))
    det = LiveDetector(reg, load_detector(REPO / "models/yolo_v3det.pt"), YOLO(str(REPO / "models/yolo11n.pt")))
    items = [(f.pts - MS, f.pts, f.bgr) for f in frames]
    return det, items, reg


def run(det, items, bs):
    d, p = [], []
    for i in range(0, len(items), bs):
        a, b = det.detect(items[i:i + bs])
        d += a
        p += b
    return d, p


@need_golden
@pytest.mark.parametrize("bs", [2, 4])
def test_detections_and_people_equal_batch(setup, bs):
    det, items, _ = setup
    d, p = run(det, items, bs)
    ok, why = det_equal(d, load("det.json")["samples"][:N], SHIFT)
    assert ok, why
    assert p == load("people.json")["samples"][:N]


@need_golden
def test_fault_unmasked_frames_are_caught(setup):
    """Fault case: detections without the field mask must not pass the equality."""
    det, items, _ = setup
    det2 = copy.copy(det)
    det2.mask = np.full_like(det.mask, 255)
    d, _ = det2.detect(items[:8])
    ok, _ = det_equal(d, load("det.json")["samples"][:8], SHIFT)
    assert not ok


@need_golden
def test_fault_one_box_changed_is_caught(setup):
    det, items, _ = setup
    d, _ = run(det, items[:8], 4)
    d[3]["dets"][0]["box"][0] += 0.1
    ok, why = det_equal(d, load("det.json")["samples"][:8], SHIFT)
    assert not ok and "sample 3" in why


@need_golden
def test_fault_wrong_registration_is_caught(setup):
    """A different H changes fx, fy and the mask: the equality must fail."""
    det, items, reg = setup
    reg2 = copy.deepcopy(reg)
    reg2["H"][0][2] += 3.0
    d, _ = LiveDetector(reg2, det.det_model, det.person_model).detect(items[:8])
    ok, _ = det_equal(d, load("det.json")["samples"][:8], SHIFT)
    assert not ok


def test_registration_not_ok_refused():
    with pytest.raises(ValueError, match="not ok"):
        LiveDetector({"status": "manual", "reason": "x", "H": None}, None, None)
