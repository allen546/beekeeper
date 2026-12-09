"""The data files: params carry the archive values and sources; band helpers; refs provenance."""
import json

import pytest

from ftc_stats.field import params as fp

ARCHIVE = {  # archive src/ftcscout/field.py @82a12cc, constants and find_* defaults
    "min_inliers": 16, "max_median_err_px": 3.5, "refine_min_sides": 3,
    "refine_max_rms_px": 1.5, "refine_max_in_image_shift_px": 120.0, "rail_height_in": 11.5, "rail_min_pts": 40,
    "rail_search_y0": 470, "cam_max_rms_px": 2.0, "cam_variant": "ppx", "near_anchor_w": 1.0,
    "hybrid_max_agree_px": 30.0, "bg_band_rows": (175, 370), "bg_min_margin": 0.08, "wall_radius": 60.0,
    "wall_min_grad": 4.5, "wall_floor_min": 80.0, "wall_min_contrast": 28.0,
}


def test_params_equal_archive_values_and_all_have_sources():
    p = fp.load_params()
    for k, v in ARCHIVE.items():
        assert getattr(p, k) == v, k
    assert (p.final_min_ecc_cc, p.final_max_sift_ecc_px) == (0.6, 8.0)  # new, not archive values (sources in params.json)
    assert len(p.near_anchors_fld) == 6 and p.near_anchors_fld[0] == (-48.0, -66.0)
    raw = json.loads((fp.FIELD_DATA / "params.json").read_text())["params"]
    assert all(v["source"] for v in raw.values())


def test_params_without_source_or_with_missing_key_are_refused(tmp_path):
    raw = json.loads((fp.FIELD_DATA / "params.json").read_text())
    bad = json.loads(json.dumps(raw))
    bad["params"]["min_inliers"]["source"] = ""
    (tmp_path / "a.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="no source"):
        fp.load_params(tmp_path / "a.json")
    del raw["params"]["rail_height_in"]
    (tmp_path / "b.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="missing"):
        fp.load_params(tmp_path / "b.json")


def test_rows_from_band():
    assert fp.rows_from_band((0, 170)) == (170, None)
    assert fp.rows_from_band((550, 720)) == (0, 550)
    assert fp.rows_from_band(None) == (0, None)
    assert fp.lohi((170, None), 720) == (170, 720) and fp.lohi((0, 550), 720) == (0, 550)
    with pytest.raises(ValueError):
        fp.rows_from_band((300, 400))  # middle band would split the field


def test_band_from_box_top_and_bottom():
    class Box:  # ftc_stats.stage1.locate.Box shape
        def __init__(self, y, h): self.y, self.h = y, h
    assert fp.band_from_box(Box(50, 120), 720, 0) == (0, 170)
    assert fp.band_from_box(Box(600, 120), 720, 0) == (600, 720)
    assert fp.band_from_box(Box(600, 100), 720, 2) == (598, 720)
    assert fp.band_from_box(Box(600, 120), 720, 0, 55) == (545, 720) and fp.band_from_box(Box(50, 120), 720, 0, 55) == (0, 170)


def test_refs_keep_provenance_and_load_plates():
    refs = fp.load_refs()
    cnshq = [r for r in refs if set(r["events"]) == {"CNSHQ1", "CNSHQ2"}]  # re-marked by Allen 2026-12-03; the archive entries missed the HIVE feet
    assert len(cnshq) == 4 and {r["view"] for r in cnshq} == {"fieldA", "fieldB"}
    for r in cnshq:
        assert r["marked_by"] == "allen" and r["overlay_band"] == [0, 170] and sum(p["label"].startswith("hive_") for p in r["points"]) == 4
    for r in refs:
        assert r["source"] == "marked" and r["events"] and r["overlay_band"]
        assert fp.Path(r["plate"]).exists()
    assert "archive" in json.loads((fp.FIELD_DATA / "refs.json").read_text())["_provenance"]["note"]
