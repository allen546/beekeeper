import json
from pathlib import Path

SPLITS = json.loads(Path("data/splits.json").read_text())


def test_overlay_split_disjoint():
    s = SPLITS["overlay_glyphs"]
    assert not set(s["train_events"]) & set(s["heldout_events"])


def test_glyph_templates_built_only_from_train_events():
    prov = Path("data/overlay/clock_glyphs.json")
    if not prov.exists():
        return  # templates not built yet; the build script asserts the split itself
    meta = json.loads(prov.read_text())
    assert set(meta["train_events"]) == set(SPLITS["overlay_glyphs"]["train_events"])
    assert not set(meta["train_events"]) & set(SPLITS["overlay_glyphs"]["heldout_events"])


def test_robot_tracker_dev_clips_listed_once():
    clips = SPLITS["robot_tracker"]["dev_clips"]
    assert len(clips) == len(set(clips))
    assert all("-Q" in c for c in clips)


def test_robot_detector_excludes_all_tracker_dev_clips():
    det = SPLITS["robot_detector"]
    excluded = {c for g in det["excluded_clips"].values() for c in g["clips"]}
    assert set(SPLITS["robot_tracker"]["dev_clips"]) <= excluded


def test_robot_detector_excluded_clips_listed_once():
    det = SPLITS["robot_detector"]
    clips = [c for g in det["excluded_clips"].values() for c in g["clips"]]
    assert len(clips) == len(set(clips))
