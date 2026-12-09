"""Unit tests for Stage 3a robot detection utilities (3D size tagging + NMS)."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ftc_stats.field import camera, geometry, params, register
from ftc_stats.track.detect import classify_box, nms, proj_cube_wh

TEST_PLATE = Path(__file__).resolve().parents[1] / "data" / "field" / "CNSHQ1_Q003.png"


def test_nms_suppresses_duplicates_keeps_distinct() -> None:
    confs = [0.9, 0.8, 0.7]
    boxes = [
        [100.0, 100.0, 200.0, 200.0],
        [102.0, 102.0, 201.0, 199.0],  # duplicate of box 0 (IoU > 0.9)
        [300.0, 100.0, 400.0, 200.0],  # separate robot
    ]
    out_c, out_b = nms(confs, boxes, thr=0.65)
    assert out_c == [0.9, 0.7]
    assert len(out_b) == 2


def test_classify_box_tags_ok_small_merged_and_out() -> None:
    p = params.load_params()
    refs = [register.prepare_ref(r, p) for r in params.load_refs() if r["day"] == "2026-11-14"]
    plate = cv2.imread(str(TEST_PLATE))
    reg = register.register_plate(plate, refs, (0, 170), p)
    H = np.asarray(reg["H"], float)
    P = camera.camera_matrix(np.asarray(reg["camera"]["params"], float), (720, 1280))

    # Synthetic robot at field center (0, -24): expected 18x18x18 cube box -> tag "ok".
    ew, eh = proj_cube_wh(P, 0.0, -24.0)
    cx, cy = geometry.to_image(H, [0.0, -33.0])  # near edge (-24 - 9 = -33)
    ok_box = [cx - ew / 2, cy - eh, cx + ew / 2, cy]
    assert classify_box(ok_box, H, P)["tag"] == "ok"

    # Tiny blob (ball / noise) -> "small"
    small_box = [cx - ew * 0.1, cy - eh * 0.2, cx + ew * 0.1, cy]
    assert classify_box(small_box, H, P)["tag"] == "small"

    # Double-wide touching pair -> "merged"
    merged_box = [cx - ew * 0.9, cy - eh, cx + ew * 0.9, cy]
    assert classify_box(merged_box, H, P)["tag"] == "merged"

    # Far outside field (spectator in stands) -> "out"
    out_box = [10.0, 200.0, 70.0, 300.0]
    assert classify_box(out_box, H, P)["tag"] == "out"
