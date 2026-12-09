"""Reference-is-final mode: a hand-marked reference's H is the truth; clip H = reference H @ plate alignment.

Real plates: the four references in data/field/ref_plates and two non-reference plates of the same two events.
"""
import dataclasses
from pathlib import Path

import cv2
import numpy as np
import pytest

from ftc_stats.field.geometry import to_image
from ftc_stats.field.lens import lens_of, to_native
from ftc_stats.field.params import load_refs, rows_from_band
from ftc_stats.field.refine import refine_homography_lines
from ftc_stats.field.register import prepare_ref, register_plate, register_to_ref, make_sift

DATA = Path(__file__).resolve().parents[1] / "data" / "field"
REFS = load_refs()
PREP = {}


def prep(P, name):
    if name not in PREP:
        PREP[name] = prepare_ref(next(r for r in REFS if r["name"] == name), P)
    return PREP[name]


def marked_field(ref):
    return np.array([p["field"] for p in ref["points"]], dtype=np.float64)


@pytest.mark.slow  # SIFT + ECC on every real reference plate, about 2-4 s each
@pytest.mark.parametrize("ref", REFS, ids=[r["name"] for r in REFS])
def test_marked_points_stay_fixed_on_the_reference_plate(P, ref):
    """Marked field points projected through the clip H on the reference plate itself land where the reference H puts them (< 1 px)."""
    plate = cv2.imread(ref["plate"])
    res = register_plate(plate, [prep(P, r["name"]) for r in REFS if r["day"] == ref["day"]], tuple(ref["overlay_band"]), P)
    assert res["status"] == "ok" and res["ref"] == ref["name"], res.get("reason")
    f = marked_field(ref)
    assert lens_of(res) == lens_of(ref)
    d = np.linalg.norm(to_image(np.array(res["H"]), f) - to_image(np.array(ref["H"]), f), axis=1)
    assert d.max() < 1.0, d
    # and the marked points themselves: what is left is the reference's own fit residual (refs.json median_error_px, up to ~15 px at its worst point)
    assert np.linalg.norm(to_native(to_image(np.array(res["H"]), f), lens_of(res)) - np.array([p["img"] for p in ref["points"]]), axis=1).max() < 20


# measured on the 4 archived CNSHQ references only (S0b references were never run through the old path)
ARCHIVED = [r for r in REFS if r.get("archive_plate")]


@pytest.mark.parametrize("ref", ARCHIVED, ids=[r["name"] for r in ARCHIVED])
def test_fault_old_path_moved_the_marked_points_and_final_mode_does_not(P, ref):
    """The behaviour this mode replaces: aligning, then refining to wall lines / rail / camera (what register_plate did before 2026-12-01).
    Measured (probe 2026-12-01): drift of the marked points from the reference H on the reference plate itself, median 14.9-16.5 px (against the clicked pixels: max 25-55 px); 2026-11-14_fieldA: median 15.5, max 18.7 px."""
    plate = cv2.imread(ref["plate"])
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    rows = rows_from_band(tuple(ref["overlay_band"]))
    aligned = register_to_ref(gray, prep(P, ref["name"]), make_sift(P), rows, P)
    old = refine_homography_lines(gray, np.array(aligned["H"]), rows, P)
    assert old["refine"] == "ok"
    f = marked_field(ref)
    ref_px = to_image(np.array(ref["H"]), f)
    old_drift = np.linalg.norm(to_image(np.array(old["H"]), f) - ref_px, axis=1)
    new_drift = np.linalg.norm(to_image(np.array(aligned["H"]), f) - ref_px, axis=1)
    assert np.median(old_drift) > 10.0 and old_drift.max() > 15.0
    assert new_drift.max() < 1.0


def test_sift_ecc_disagreement_is_manual_not_a_silent_fallback(P):
    """CNSHQ1_Q003: SIFT and ECC differ by about 0.7 px. With a 0.1 px bound the clip must be manual; the archive kept the SIFT H."""
    plate = cv2.imread(str(DATA / "CNSHQ1_Q003.png"))
    refs = [prep(P, r["name"]) for r in REFS if r["day"] == "2026-11-14"]
    assert register_plate(plate, refs, (0, 170), P)["status"] == "ok"
    res = register_plate(plate, refs, (0, 170), dataclasses.replace(P, final_max_sift_ecc_px=0.1))
    assert res["status"] == "manual" and res["H"] is None and "disagree" in res["reason"]


def test_low_ecc_correlation_is_manual(P):
    plate = cv2.imread(str(DATA / "CNSHQ1_Q003.png"))  # measured cc 0.875
    refs = [prep(P, r["name"]) for r in REFS if r["day"] == "2026-11-14"]
    res = register_plate(plate, refs, (0, 170), dataclasses.replace(P, final_min_ecc_cc=0.95))
    assert res["status"] == "manual" and res["H"] is None and "ECC correlation" in res["reason"]


def test_too_few_inliers_other_venue_and_moved_view_are_manual(P):
    refs = [prep(P, r["name"]) for r in REFS if r["day"] == "2026-11-14"]
    noise = np.random.default_rng(1).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    res = register_plate(noise, refs, (0, 170), P)
    assert res["status"] == "manual" and res["H"] is None and res["reason"]
    # the field is still the same but a different, wide view (3x zoom out): too little matches, no guess
    plate = cv2.imread(str(DATA / "CNSHQ1_Q003.png"))
    small = np.full_like(plate, 40)
    small[240:480, 427:853] = cv2.resize(plate, (426, 240))
    res2 = register_plate(small, refs, (0, 170), P)
    assert res2["status"] == "manual" and res2["H"] is None


def test_reference_without_a_person_is_refused(P):
    ref = dict(REFS[0], source="pose")
    with pytest.raises(ValueError, match="hand-marked"):
        prepare_ref(ref, P)
