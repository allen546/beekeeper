"""Tape corners as floor points (LOADING ZONE, GARDEN), 2026-12-03."""
import json
from pathlib import Path

import pytest

from ftc_stats.field.marked import FIELD_OF, TAPE, SHORT_LABELS, make_points

from .test_marked import _script

Z = json.loads(Path("data/field/game_3d.json").read_text())["zones"]


def test_tape_corners_are_the_outer_corners_of_the_zones_in_game_3d():
    def corners(z):
        return {(x, y) for x in Z[z]["x_in"] for y in Z[z]["y_in"]}
    assert {TAPE["lz_R_far"], TAPE["lz_R_near"]} <= corners("loading_zone_blue")
    assert {TAPE["lz_L_far"], TAPE["lz_L_near"]} <= corners("loading_zone_red")
    assert TAPE["garden_far"] in corners("garden_blue") and TAPE["garden_near"] in corners("garden_red")
    for a, b in (("lz_R_far", "lz_L_near"), ("lz_R_near", "lz_L_far"), ("garden_far", "garden_near")):
        assert TAPE[a] == (-TAPE[b][0], -TAPE[b][1])  # the half turn that swaps the alliances


def test_tape_points_are_marked_points_and_not_in_the_short_list():
    assert make_points({"lz_R_far": (5, 6)})[0]["field"] == [61.0, -24.5]
    assert not set(TAPE) & set(SHORT_LABELS) and set(TAPE) <= set(FIELD_OF)


@pytest.mark.parametrize("mirrored", [True, False])
def test_tape_points_are_refused_on_a_mirrored_feed(tmp_path, mirrored):
    mod = _script("mark_ref_tape")
    c = tmp_path / "c.json"
    c.write_text(json.dumps({"lz_R_far": [5, 6]}))
    refs = tmp_path / "refs.json"
    refs.write_text(json.dumps({"refs": []}))
    args = ["--event", "X", "--day", "2026-01-01", "--view", "v", "--plate", "data/field/ref_plates/CAONNYQ_2026-11-21_main.png",
            "--by", "t", "--plate-source", "t", "--band", "548,720", "--refs", str(refs), "--points-json", str(c)]
    assert mod.main(args + (["--mirrored"] if mirrored else [])) == (2 if mirrored else 1)  # 1: too few points


def test_a_far_worse_layout_cannot_be_saved():
    """USRINKS 2026-12-03: full 65 px, fit550 8 px was accepted."""
    w = _script("mark_ref_layout").wrong_layout
    assert "fit550" in w({"full": 65.0, "stretch43": 70.0, "fit550": 8.0}, "full")
    assert w({"full": 12.0, "stretch43": 84.0, "fit550": 82.0}, "full") is None
    assert w({"full": 65.0, "stretch43": 1.0, "fit550": 8.0}, "fit550") is None
    assert w({}, "full") is None
