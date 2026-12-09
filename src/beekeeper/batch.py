"""End-to-end Stages 2 (semi-auto) -> 3 (track) -> 2D field projection & analytics runner for one match clip.

Usage (from USB clip manifest, using an env with torch + ultralytics + scipy + rapidocr_onnxruntime):
    PYTHONPATH=src python scripts/run_match.py \
        --match-id CNSHQ1-Q007 --out work/matches/CNSHQ1-Q007 --render-video

Or with explicit clip/teams:
    PYTHONPATH=src python scripts/run_match.py \
        --clip /path/to/clip.mp4 --event CNSHQ1 --match-start 3.814 \
        --red 19641,22406 --blue 19914,25218 --out work/matches/CNSHQ1-Q007
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]  # product-repo change: was parents[1] plus a sys.path bootstrap; the package is now installed

from ftc_stats.clip_reader import iter_frames, load_manifest
from ftc_stats.track.hidden import apply_hidden
from ftc_stats.track.occluder import floor_fn
from ftc_stats.track.people import DEFAULT_PERSON_WEIGHTS as _PW, detect_people_clip
from ftc_stats.events.detect_events import detect_hive_tips, detect_leave_and_park
from ftc_stats.field import params as field_params
from ftc_stats.field.lens import lens_of
from ftc_stats.field.plate import fill_band, locate_band
from ftc_stats.field.project_game import project_game_rois
from ftc_stats.field.register import register_clip_plate
from ftc_stats.field.render import render_result
from ftc_stats.stats.analytics import analyze_match_tracks
from ftc_stats.stats.metrics import credit_match
from ftc_stats.track.detect import detect_clip, load_detector
from ftc_stats.track.signs import anchor_tracklets
from ftc_stats.track.solve import (
    bridge_and_assemble,
    build_edges,
    build_tracklets,
    clean_dets,
    seed_starts,
    solve_milp_paths,
    stabilize_tracks_projection,
)
from ftc_stats.track.viz2d import render_match_summary_2d, render_replay_video

DEFAULT_CLIPS_ROOT = Path("/Volumes/64GB USB/ftc-store/clips")
DEFAULT_PERSON_WEIGHTS = REPO / _PW
DEFAULT_DET_WEIGHTS = REPO / "models" / "yolo_v3det.pt"  # product-repo change: was an absolute archive path


def make_plate_from_clip(clip_path: Path, match_start_s: float, p: field_params.FieldParams, band=None):
    frames_bgr = [
        fs.bgr for fs in iter_frames(clip_path, match_start_s, t_start=0.0, t_end=158.0, keyframes_only=True, size=(1280, 720))
    ]
    if len(frames_bgr) < 5:
        frames_bgr = [
            fs.bgr for fs in iter_frames(clip_path, match_start_s, t_start=5.0, t_end=155.0, fps=0.2, size=(1280, 720))
        ]
    rgb_stack = np.stack([f[..., ::-1] for f in frames_bgr], axis=0)
    if band is None:
        band, _, _ = locate_band(rgb_stack, p)
    med_bgr = np.median(np.stack(frames_bgr, axis=0), axis=0).astype(np.uint8)
    if band is not None:
        med_bgr = fill_band(med_bgr, band)
    return np.ascontiguousarray(med_bgr), band


def run_match(
    clip_path: Path,
    event: str,
    match_start_s: float,
    teams: dict[str, list[str]],
    *,
    det_weights: Path,
    out_dir: Path,
    match_id: str = "",
    band: tuple[int, int] | None = None,
    device: str | None = None,
    render_video: bool = False,
    run_tips: bool = False,
    model=None,
    person_weights: Path = DEFAULT_PERSON_WEIGHTS,
    person_model=None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    t_all = time.time()

    # Stage 2: Semi-automatic field registration against hand-marked venue references
    t0 = time.time()
    p = field_params.load_params()
    plate_bgr, band = make_plate_from_clip(clip_path, match_start_s, p, band=band)
    reg = register_clip_plate(plate_bgr, event, band, p)
    timings["stage2_s"] = round(time.time() - t0, 2)
    (out_dir / "field.json").write_text(json.dumps(reg, indent=1))
    cv2.imwrite(str(out_dir / "field_check.jpg"), render_result(plate_bgr, reg, label=match_id or event))
    if reg.get("status") != "ok":
        return {"status": "field_manual", "reason": reg.get("reason"), "timings": timings}

    # Stage 3a: 1-class robot detection @ 12.5 fps
    t0 = time.time()
    det_model = model if model is not None else load_detector(det_weights)
    det = detect_clip(clip_path, match_start_s, reg, det_model, fps=12.5, device=device, field_params=p)
    timings["stage3a_detect_s"] = round(time.time() - t0, 2)
    (out_dir / "det.json").write_text(json.dumps(det))

    # Stage 3b + 3c: Tracklets (isolated + parked + contact) -> RapidOCR signs -> N-robot MILP -> snap + bridge
    t0 = time.time()
    samples = [{"t": s["t"], "dets": clean_dets(s["dets"])} for s in det["samples"]]
    n_robots = sum(len(v) for v in teams.values())
    seed_t, seed_dets = seed_starts(samples, n_robots, t_start=0.0)
    trks, seed_ids = build_tracklets(samples, seed_t, seed_dets)
    anchors = anchor_tracklets(clip_path, match_start_s, trks, teams, always_ids=set(seed_ids))
    timings["stage3b_signs_s"] = round(time.time() - t0, 2)

    t0 = time.time()
    edges = build_edges(trks)
    paths, alliance_left = solve_milp_paths(trks, edges, seed_ids, teams, anchors=anchors)
    all_ts = [s["t"] for s in samples]
    tracks = bridge_and_assemble(trks, paths, all_ts, teams, samples=samples)
    tracks = stabilize_tracks_projection(tracks, np.asarray(reg["H"], dtype=np.float64), reg["camera"]["params"], lens=lens_of(reg))
    timings["stage3c_solve_s"] = round(time.time() - t0, 2)

    # Stage 3d: person boxes + hidden-robot pass (docs/tracker-occlusion-plan.md step 3)
    t0 = time.time()
    if person_model is None:
        from ultralytics import YOLO
        person_model = YOLO(str(person_weights))
    people = detect_people_clip(clip_path, match_start_s, person_model, device=device)
    (out_dir / "people.json").write_text(json.dumps(people))
    (out_dir / "tracks_solver.json").write_text(json.dumps({"match_id": match_id, "alliance_left": alliance_left, "teams": teams, "tracks": tracks}))
    tracks, hidden_log = apply_hidden(tracks, det["samples"], people["samples"], floor_of=floor_fn(reg))
    timings["stage3d_hidden_s"] = round(time.time() - t0, 2)
    (out_dir / "tracks.json").write_text(json.dumps({"match_id": match_id, "alliance_left": alliance_left, "teams": teams,
                                                     "tracks": tracks, "hidden_log": hidden_log}))

    # Project 3D game ROIs using inferred alliance_left (handles flipped venues like USRINKS)
    rois = project_game_rois(reg["camera"]["params"], img_shape=(720, 1280), overlay_band=band, alliance_left=alliance_left, lens=lens_of(reg))
    reg["game_rois"] = rois
    (out_dir / "field.json").write_text(json.dumps(reg, indent=1))

    # First-round 2D trajectory analytics (collisions, close contact, pins, mobility, zone occupancy, LEAVE/PARK)
    t0 = time.time()
    analytics = analyze_match_tracks(tracks, alliance_left=alliance_left)
    timings["analytics_s"] = round(time.time() - t0, 2)
    (out_dir / "analytics.json").write_text(json.dumps(analytics, indent=1))

    # 2D top-down field summary PNG (+ optional side-by-side replay MP4)
    t0 = time.time()
    summary_img = render_match_summary_2d(tracks, analytics, match_id=match_id, alliance_left=alliance_left)
    cv2.imwrite(str(out_dir / "field_2d_summary.png"), summary_img)
    if render_video:
        render_replay_video(
            clip_path, match_start_s, tracks, analytics,
            out_dir / "field_2d_replay.mp4",
            alliance_left=alliance_left, match_id=match_id,
        )
    timings["viz2d_s"] = round(time.time() - t0, 2)

    # Optional Stage 4A HIVE TIP baseline + Stage 5 credit summary
    tips_out = None
    stats_out = None
    if run_tips:
        t0 = time.time()
        lp = detect_leave_and_park(tracks, alliance_left=alliance_left)
        tips_out = detect_hive_tips(clip_path, match_start_s, rois["hive_rois"])
        stats_out = credit_match(teams, tips_out, [], lp)
        timings["stage4a_tips_s"] = round(time.time() - t0, 2)

    timings["total_s"] = round(time.time() - t_all, 2)
    summary = {
        "status": "ok",
        "match_id": match_id,
        "event": event,
        "alliance_left": alliance_left,
        "field_ref": reg.get("ref"),
        "field_ecc_cc": reg.get("ecc_cc"),
        "timings": timings,
        "match_summary": analytics["match_summary"],
        "per_robot": analytics["per_robot"],
    }
    if tips_out is not None:
        summary["tips"] = {al: len(v) for al, v in tips_out.items()}
        summary["stats"] = stats_out
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--match-id", default="", help="Look up clip, start time, event, and teams in manifest.jsonl")
    ap.add_argument("--clips-root", type=Path, default=DEFAULT_CLIPS_ROOT)
    ap.add_argument("--clip", type=Path, default=None)
    ap.add_argument("--event", default="")
    ap.add_argument("--match-start", type=float, default=None)
    ap.add_argument("--red", default="", help="Comma-separated red team numbers")
    ap.add_argument("--blue", default="", help="Comma-separated blue team numbers")
    ap.add_argument("--det-weights", type=Path, default=DEFAULT_DET_WEIGHTS)
    ap.add_argument("--person-weights", type=Path, default=DEFAULT_PERSON_WEIGHTS)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--render-video", action="store_true", help="Write synchronized broadcast + 2D replay MP4")
    ap.add_argument("--run-tips", action="store_true", help="Also run Stage 4A HIVE TIP baseline")
    a = ap.parse_args()

    if a.match_id:
        mf = load_manifest(a.clips_root / "manifest.jsonl")
        if a.match_id not in mf:
            raise SystemExit(f"Match {a.match_id} not found in {a.clips_root / 'manifest.jsonl'}")
        rec = mf[a.match_id]
        clip_path = a.clips_root / rec["clip"]["rel_path"]
        event = a.event or rec.get("event") or a.match_id.split("-")[0]
        match_start = float(rec["clip"]["match_start_s"]) if a.match_start is None else a.match_start
        teams = {al: [str(t) for t in rec["teams"][al]] for al in ("red", "blue")}
    else:
        if not a.clip or a.match_start is None or not a.event:
            raise SystemExit("Provide either --match-id or all of --clip, --event, --match-start")
        clip_path = a.clip
        event = a.event
        match_start = a.match_start
        teams = {
            "red": [t.strip() for t in a.red.split(",") if t.strip()],
            "blue": [t.strip() for t in a.blue.split(",") if t.strip()],
        }

    res = run_match(
        clip_path, event, match_start, teams,
        det_weights=a.det_weights, out_dir=a.out, match_id=a.match_id,
        device=a.device, render_video=a.render_video, run_tips=a.run_tips, person_weights=a.person_weights,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
