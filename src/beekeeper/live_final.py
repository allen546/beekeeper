"""I4 part 5: the final pass at match end. The result is the frozen batch result.

`final_pass` makes the registration exactly as `batch.run_match` does (median plate of the whole match). Then:
- If live detections are given and the live run used the same registration (same H, camera and band, compared
  value by value), the detections are what `detect_clip` returns on this file (shown by tests/live and the
  measurement note), so re-detection is skipped and the rest of `run_match` runs from them.
- Otherwise (or when `render_video` / `run_tips` are asked) `run_match` is called as is.
The live people detections are reused the same way, only when they cover every sample (no shedding).
Signs in the final pass are the frozen `anchor_tracklets` on the clip file: no cache, no stored crops.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from beekeeper import batch
from beekeeper.live_solve import solve_chain
from ftc_stats.field import params as field_params
from ftc_stats.field.lens import lens_of
from ftc_stats.field.project_game import project_game_rois
from ftc_stats.field.register import register_clip_plate
from ftc_stats.field.render import render_result
from ftc_stats.stats.analytics import analyze_match_tracks
from ftc_stats.track.occluder import floor_fn
from ftc_stats.track.people import detect_people_clip
from ftc_stats.track.signs import anchor_tracklets
from ftc_stats.track.viz2d import render_match_summary_2d


def same_registration(a: dict, b: dict) -> bool:
    """True when two registrations give identical detection inputs (H, camera params, band, lens)."""
    try:
        return (a["H"] == b["H"] and a["camera"]["params"] == b["camera"]["params"]
                and a.get("overlay_band") == b.get("overlay_band") and lens_of(a) == lens_of(b))
    except (KeyError, TypeError):
        return False


def final_pass(clip_path: Path, event: str, match_start_s: float, teams: dict[str, list[str]], *, out_dir: Path,
               det_weights: Path = batch.DEFAULT_DET_WEIGHTS, match_id: str = "", live_det: dict | None = None,
               live_reg: dict | None = None, live_people: list[dict] | None = None, person_model=None,
               model=None, device: str | None = None, render_video: bool = False, run_tips: bool = False) -> dict:
    """Returns the run_match summary plus `final_pass: {reused_detections, reused_people, reason}`."""
    clip_path, out_dir = Path(clip_path), Path(out_dir)
    if live_det is None or live_reg is None or render_video or run_tips:
        res = batch.run_match(clip_path, event, match_start_s, teams, det_weights=det_weights, out_dir=out_dir, match_id=match_id,
                              device=device, render_video=render_video, run_tips=run_tips, model=model, person_model=person_model)
        res["final_pass"] = {"reused_detections": False, "reused_people": False,
                             "reason": "run_match as is (no live detections, or video/tips asked)"}
        return res
    out_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    t_all = time.time()
    t0 = time.time()
    p = field_params.load_params()
    plate_bgr, band = batch.make_plate_from_clip(clip_path, match_start_s, p)
    reg = register_clip_plate(plate_bgr, event, band, p)
    timings["stage2_s"] = round(time.time() - t0, 2)
    (out_dir / "field.json").write_text(json.dumps(reg, indent=1))
    cv2.imwrite(str(out_dir / "field_check.jpg"), render_result(plate_bgr, reg, label=match_id or event))
    if reg.get("status") != "ok":
        return {"status": "field_manual", "reason": reg.get("reason"), "timings": timings}
    if not same_registration(reg, live_reg):
        res = batch.run_match(clip_path, event, match_start_s, teams, det_weights=det_weights, out_dir=out_dir, match_id=match_id,
                              device=device, model=model, person_model=person_model)
        res["final_pass"] = {"reused_detections": False, "reused_people": False,
                             "reason": "live registration differs from the batch registration: run_match as is"}
        return res
    det = live_det
    (out_dir / "det.json").write_text(json.dumps(det))
    t0 = time.time()
    people_ok = live_people is not None and [s["t"] for s in live_people] == [s["t"] for s in det["samples"]]
    if people_ok:
        people = {"samples": live_people}
    else:
        if person_model is None:
            from ultralytics import YOLO
            person_model = YOLO(str(batch.DEFAULT_PERSON_WEIGHTS))
        people = detect_people_clip(clip_path, match_start_s, person_model, device=device)
    (out_dir / "people.json").write_text(json.dumps(people))
    anchor_fn = lambda trks, seed_ids, tm: anchor_tracklets(clip_path, match_start_s, trks, tm, always_ids=seed_ids)  # noqa: E731
    r = solve_chain(det["samples"], people["samples"], teams, reg, anchor_fn)
    (out_dir / "tracks_solver.json").write_text(json.dumps({"match_id": match_id, "alliance_left": r["alliance_left"], "teams": teams, "tracks": r["tracks_solver"]}))
    tracks, alliance_left = r["tracks"], r["alliance_left"]
    (out_dir / "tracks.json").write_text(json.dumps({"match_id": match_id, "alliance_left": alliance_left, "teams": teams,
                                                     "tracks": tracks, "hidden_log": r["hidden_log"]}))
    timings["stage3_rest_s"] = round(time.time() - t0, 2)
    rois = project_game_rois(reg["camera"]["params"], img_shape=(720, 1280), overlay_band=band, alliance_left=alliance_left, lens=lens_of(reg))
    reg["game_rois"] = rois
    (out_dir / "field.json").write_text(json.dumps(reg, indent=1))
    analytics = analyze_match_tracks(tracks, alliance_left=alliance_left)
    (out_dir / "analytics.json").write_text(json.dumps(analytics, indent=1))
    cv2.imwrite(str(out_dir / "field_2d_summary.png"), render_match_summary_2d(tracks, analytics, match_id=match_id, alliance_left=alliance_left))
    timings["total_s"] = round(time.time() - t_all, 2)
    summary = {"status": "ok", "match_id": match_id, "event": event, "alliance_left": alliance_left, "field_ref": reg.get("ref"),
               "field_ecc_cc": reg.get("ecc_cc"), "timings": timings, "match_summary": analytics["match_summary"],
               "per_robot": analytics["per_robot"],
               "final_pass": {"reused_detections": True, "reused_people": people_ok, "reason": "live registration equals batch registration"}}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary
