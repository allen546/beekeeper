"""Golden on real Shanghai plates, reference-is-final mode (2026-12-01).

Plates: the four hand-marked references (data/field/ref_plates) and two non-reference plates (tests/data/field:
CNSHQ1_Q003, CNSHQ2_Q006), registered with the top bar band (0, 170). Nobody has checked the non-reference H by eye
yet; what these tests pin is measured behaviour (work/probe 2026-12-01, numbers in the comments), not a person's truth.

Before this mode the golden compared with the archive's line-refined H (tests/data/field/golden_rail3.json). The final H
differs from that H by a median 3.2-6.4 in and at most 12.5 in on a 15-point grid, because the marked H and the refined H
disagree away from the marked points; the archive file is kept only for that gross-error bound (GROSS_IN).
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from ftc_stats.field.geometry import to_field, to_image
from ftc_stats.field.params import load_refs
from ftc_stats.field.register import prepare_ref, register_plate

DATA = Path(__file__).resolve().parents[1] / "data" / "field"
REF_PLATES = Path(__file__).resolve().parents[2] / "data" / "field" / "ref_plates"
CASES = json.loads((DATA / "golden_rail3.json").read_text())["cases"]
GRID = np.array([[x, y] for x in (-48.0, 0.0, 48.0) for y in (-48.0, -24.0, 0.0, 24.0, 48.0)])
GROSS_IN = 15.0  # measured max 12.49 in (CNSHQ2_Q006); a wrong field or a wrong reference moves H by far more


def plate_path(c):
    return (REF_PLATES if c["kind"] == "reference" else DATA) / f"{c['clip']}.png"


@pytest.fixture(scope="module")
def day_refs(P):
    refs = load_refs()
    return {d: [prepare_ref(r, P) for r in refs if r["day"] == d] for d in ("2026-11-14", "2026-11-15")}


def in_image_grid(H_old):
    img = to_image(H_old, GRID)
    ok = (img[:, 0] >= 0) & (img[:, 0] < 1280) & (img[:, 1] >= 170) & (img[:, 1] < 720)
    assert ok.sum() >= 12, "too few in-image points to compare"
    return img[ok], GRID[ok]


@pytest.mark.parametrize("case", CASES, ids=[c["clip"] for c in CASES])
def test_registers_ok_against_the_days_references(P, day_refs, case):
    plate = cv2.imread(str(plate_path(case)))
    assert plate is not None and plate.shape == (720, 1280, 3)
    res = register_plate(plate, day_refs[case["day"]], (0, 170), P)
    if case["clip"] == "CNSHQ2_Q006":  # on the re-marked floors (2026-12-03) the right field's SIFT/ECC gap is 16.8 px: manual, never the other field's floor
        assert res["status"] == "manual" and res["H"] is None and "another field" in res["reason"]
        return
    assert res["status"] == "ok", res.get("reason")
    assert res["final"] is True and res["field_by"] == "background"
    assert res["inliers"] >= P.min_inliers and res["ecc_cc"] >= P.final_min_ecc_cc and res["sift_ecc_px"] <= P.final_max_sift_ecc_px
    assert res["camera"]["params"] and res["camera"]["grid_rms_px"] < 0.5
    img, fld = in_image_grid(np.array(case["H"]))
    assert np.linalg.norm(to_field(np.array(res["H"]), img) - fld, axis=1).max() < GROSS_IN
    if case["kind"] == "reference":  # a reference registered against itself keeps its own marked H
        assert res["inliers"] > 1000 and res["ecc_cc"] > 0.999
        ref = next(r for r in day_refs[case["day"]] if r["name"] == res["ref"])
        assert ref["name"] == res["ref"]
        assert np.linalg.norm(to_image(np.array(res["H"]), GRID) - to_image(np.array(ref["H"]), GRID), axis=1).max() < 0.01  # px


def test_plate_of_one_field_is_not_registered_against_the_other_fields_reference(P, day_refs):
    """CNSHQ1_Q003 shows field A; with only the day's field B reference the clip must be manual (fails if the field is ignored)."""
    only_b = [r for r in day_refs["2026-11-14"] if r["view"] == "fieldB"]
    res = register_plate(cv2.imread(str(DATA / "CNSHQ1_Q003.png")), only_b, (0, 170), P)
    assert res["status"] == "manual" and res["H"] is None and res["reason"]
