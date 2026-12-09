"""Mark one field reference plate by hand (Stage 2 semi-automatic): click named points, preview, accept.

Needs a window, so run it with the GUI build of OpenCV (the project has the headless one):

  PYTHONPATH=src uv run --no-project --with numpy --with opencv-python python scripts/field/mark_ref.py \\
      --event USIAMILKM1 --day 2026-11-21 --view main --plate work/plates/USIAMILKM1_Q010.png \\
      --by allen --plate-source "median plate of USIAMILKM1-Q010.mp4 (make_plate)"

By default it asks a short list: 14 floor points (far corners, side walls at y 0 and -48, the 4 HIVE feet, 3
near-field tile crossings, near wall centre); --full asks all 56 catalogue points. After them it asks for the tape corners (marked.TAPE; not on mirrored feeds): skip any that is hidden or looks misplaced.
Then it asks for 8 wall points (3 per side wall, 2 on the far wall): any spot where the wall meets
the floor, for where no seam shows; only the distance from the wall counts in the fit. s = skip. Then 3 beam points: any spot on the near top edge of the HIVE crossbar, the beam above the sign (where its front and top face meet;
the upper outline when the top face is not seen).
They are not fitted; the preview and refs.json (`hive_check`) report how far the floor-only camera misplaces heights.
Keys while marking: click = place the asked point; press on a placed point and drag = move it (the loupe shows the spot); s = skip (not visible); b = back one point; Enter = keep the
pre-filled position (with --prefill-model); d = done (needs >= 8 points); q or Esc = quit, nothing is written.
Preview: every point shows its error in px (green; orange over 6; red over 10, which refuses the fit). Drag a point to
move it, the fit follows on release. a = accept and write (not when refused); r = back to marking; q = quit.
On accept it writes data/field/ref_plates/<event>_<day>_<view>.png (a copy of the plate), <name>_check.jpg (the
preview) and appends the entry to data/field/refs.json (marked_by, marked_date, plate_source, points, H, errors).
Only a person runs this. --points-json FILE (label -> [x, y]) replaces the window for tests and re-runs.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from ftc_stats.field.marked import (AXIS_OF, BEAM_LABELS, CATALOGUE, SHORT_LABELS, FIELD_OF, TAPE, TAPE_LABELS, WALL_LABELS, LIMIT_PX, MIN_POINTS, WARN_PX, Session, append_ref, camera_for_floor_h, fit_marked,
                                    hive_check, split_clicks,
                                    MarkError, make_entry, make_points, make_walls, wall_errors_px, wall_of, lens_of, prefill_clicks, reprojection_px)
from ftc_stats.field.geometry import to_image
from ftc_stats.field.lens import LAYOUTS, PLAIN, Lens, to_native
from ftc_stats.field.params import FIELD_DATA, rows_from_band
from ftc_stats.field.render import render_check

WIN = "mark_ref"
LOUPE_N, LOUPE_ZOOM = 27, 5
PAD = (80, 20, 80, 150)  # black margins (left, top, right, bottom): all text, loupe and schematic go into the bottom one
DRAG_RADIUS_PX = 10  # a press this close to a placed point picks it up instead of placing the next one


def parse_band(s: str) -> tuple[int, int]:
    a, b = (int(v) for v in s.split(","))
    return a, b


def padded(plate) -> np.ndarray:
    return cv2.copyMakeBorder(plate, PAD[1], PAD[3], PAD[0], PAD[2], cv2.BORDER_CONSTANT)


def in_picture(plate, x, y) -> bool:
    return 0 <= x < plate.shape[1] and 0 <= y < plate.shape[0]


def axle_by_layout(plate, points, axis_clicks, walls=()) -> dict[str, float]:
    """Largest axle error (px) under each known layout, {} without axle clicks."""
    out = {}
    for s in LAYOUTS if axis_clicks else ():
        try:
            fit = fit_marked(points, Lens(0.0, *LAYOUTS[s]), walls)
        except MarkError:
            continue
        cam = camera_for_floor_h(np.array(fit["H"]), plate.shape[:2])
        chk = hive_check(cam["params"] if cam else None, axis_clicks, plate.shape[:2], lens_of(fit))
        if chk:
            out[s] = chk["max_err_px"]
    return out


TAPE_HELP = "OUTER corner of the taped zone on the floor (lz = loading zone, garden = its inner end); s = skip"
BEAM_HELP = "crossbar above the sign: NEAR TOP EDGE (front face meets top face), any spot; s = skip"
WALL_HELP = "any spot where this wall meets the floor, spread out; s = skip"


def field_xy(label):
    """Field spot of a label for the schematic; a wall point shows at the middle of its wall."""
    w = wall_of(label)
    if w:
        return {"wall_left": (-72.0, 0.0), "wall_right": (72.0, 0.0), "wall_far": (0.0, 72.0), "wall_near": (0.0, -72.0)}[w]
    return (FIELD_OF.get(label) or AXIS_OF[label])[:2]


def wrong_layout(trials: dict[str, float], layout: str) -> str | None:
    """Reason not to save: this layout's height error is over 25 px and another layout's is under half of it (None = fine)."""
    e = trials.get(layout)
    other = min((v, s) for s, v in trials.items() if s != layout) if len(trials) > 1 else None
    if e is None or other is None or e <= 25 or other[0] >= e / 2:
        return None
    return f"LAYOUT {layout} is {e:.0f} px off, {other[1]} {other[0]:.0f} px: not saved. Squeezed feed? q, then tell Claude (drag a wrong beam point first)"


def draw_marking(plate, sess: Session, cursor, band) -> np.ndarray:
    vis = padded(plate)
    pic = vis[PAD[1]:PAD[1] + plate.shape[0], PAD[0]:PAD[0] + plate.shape[1]]  # a view: drawing on it stays off the margins
    for lab, (x, y) in sess.clicks.items():
        cv2.drawMarker(pic, (int(round(x)), int(round(y))), (0, 255, 0), cv2.MARKER_CROSS, 12, 1)
        cv2.putText(pic, lab, (int(x) + 5, int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1, cv2.LINE_AA)
    y0 = PAD[1] + plate.shape[0] + 8
    lab = sess.label
    if lab is not None:
        if lab in sess.guess:
            gx, gy = sess.guess[lab]
            cv2.circle(pic, (int(round(gx)), int(round(gy))), 9, (0, 255, 255), 1, cv2.LINE_AA)
        fx, fy = field_xy(lab)
        where = WALL_HELP if wall_of(lab) else TAPE_HELP if lab in TAPE else BEAM_HELP if lab in BEAM_LABELS else f"field x={fx:g} in, y={fy:g} in"
        msg = f"[{sess.i + 1}/{len(sess.labels)}] {lab}   {where}   (placed {len(sess.clicks)})"
        keys = "click = place   drag = move   s = not visible   b = back   Enter = keep guess   d = done   q = quit"
    else:
        msg, keys = f"all points answered (placed {len(sess.clicks)})", "d = fit and preview   b = back   q = quit"
    cv2.putText(vis, msg, (212, y0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, keys, (212, y0 + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    # schematic of the field with the asked point (X right, Y up = away from the audience)
    s0 = (1290, y0)
    cv2.rectangle(vis, s0, (s0[0] + 132, s0[1] + 132), (40, 40, 40), -1)
    for k in range(7):
        t = int(k * 132 / 6)
        cv2.line(vis, (s0[0] + t, s0[1]), (s0[0] + t, s0[1] + 132), (90, 90, 90), 1)
        cv2.line(vis, (s0[0], s0[1] + t), (s0[0] + 132, s0[1] + t), (90, 90, 90), 1)
    def sch(xy):
        return int(s0[0] + (xy[0] + 72) / 144 * 132), int(s0[1] + (72 - xy[1]) / 144 * 132)
    for l2 in sess.clicks:
        cv2.circle(vis, sch(field_xy(l2)), 2, (0, 255, 0), -1)
    if lab is not None:
        cv2.circle(vis, sch(field_xy(lab)), 5, (0, 0, 255), -1)
    draw_loupe(vis, plate, cursor, y0)
    return vis


def draw_loupe(vis, plate, cursor, y0) -> None:
    cx, cy = cursor
    half = LOUPE_N // 2
    pad = cv2.copyMakeBorder(plate, half, half, half, half, cv2.BORDER_CONSTANT)
    crop = pad[max(cy, 0):max(cy, 0) + LOUPE_N, max(cx, 0):max(cx, 0) + LOUPE_N]
    if crop.shape[0] == LOUPE_N and crop.shape[1] == LOUPE_N:
        z = cv2.resize(crop, None, fx=LOUPE_ZOOM, fy=LOUPE_ZOOM, interpolation=cv2.INTER_NEAREST)
        c = z.shape[0] // 2
        cv2.line(z, (c, 0), (c, z.shape[0]), (0, 0, 255), 1)
        cv2.line(z, (0, c), (z.shape[1], c), (0, 0, 255), 1)
        vis[y0:y0 + z.shape[0], 10:10 + z.shape[1]] = z


def mark_in_window(plate, sess: Session, band) -> str:
    """Run the click loop. Returns "done" or "quit"."""
    cursor = [640, 360]
    drag = [None]  # label being dragged

    def on_mouse(ev, x, y, flags, _):
        x, y = x - PAD[0], y - PAD[1]
        cursor[0], cursor[1] = x, y
        if ev == cv2.EVENT_LBUTTONDOWN:
            drag[0] = sess.nearest((x, y), DRAG_RADIUS_PX)
            if drag[0] is None and not sess.finished and in_picture(plate, x, y):
                sess.place((x, y))
        elif ev == cv2.EVENT_MOUSEMOVE and drag[0] is not None and flags & cv2.EVENT_FLAG_LBUTTON and in_picture(plate, x, y):
            sess.move(drag[0], (x, y))
        elif ev == cv2.EVENT_LBUTTONUP:
            drag[0] = None

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)
    while True:
        cv2.imshow(WIN, draw_marking(plate, sess, tuple(cursor), band))
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("q"), 27):
            return "quit"
        elif k == ord("s") and not sess.finished:
            sess.skip()
        elif k == ord("b"):
            sess.back()
        elif k in (13, 10):
            sess.accept()
        elif k == ord("d"):
            if sess.ready:
                return "done"
            print(f"need at least {MIN_POINTS} points, have {len(sess.clicks)}")


def preview_in_window(plate, sess: Session, band, preview_out=None, layout="full"):
    """Show the fit (also a refused one) with every point's error; dragging a point refits.

    Returns (answer, points, build_preview result); answer is "accept", "redo" or "quit"."""
    cursor, drag, dirty = [640, 360], [None], [True]

    def on_mouse(ev, x, y, flags, _):
        x, y = x - PAD[0], y - PAD[1]
        cursor[0], cursor[1] = x, y
        if ev == cv2.EVENT_LBUTTONDOWN:
            drag[0] = sess.nearest((x, y), DRAG_RADIUS_PX, skip_asked=False)
        elif ev == cv2.EVENT_MOUSEMOVE and drag[0] is not None and flags & cv2.EVENT_FLAG_LBUTTON and in_picture(plate, x, y):
            sess.move(drag[0], (x, y))
        elif ev == cv2.EVENT_LBUTTONUP:
            dirty[0] = dirty[0] or drag[0] is not None
            drag[0] = None

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)
    while True:
        if dirty[0]:
            dirty[0] = False
            floor, axis = split_clicks(sess.clicks)
            points = make_points(floor)
            built = build_preview(plate, points, band, axis, layout, make_walls(sess.clicks))
            print(built[3], flush=True)
            bad_layout = wrong_layout(axle_by_layout(plate, points, axis, make_walls(sess.clicks)), layout) if built[0] is not None else None
        vis = built[2].copy()
        if drag[0] is not None:
            cv2.drawMarker(vis, tuple(int(v) + o for v, o in zip(sess.clicks[drag[0]], PAD)), (255, 0, 255), cv2.MARKER_CROSS, 14, 1)
        y0 = PAD[1] + plate.shape[0] + 8
        draw_loupe(vis, plate, tuple(cursor), y0)
        col = (255, 255, 255) if built[0] is not None else (80, 80, 255)
        for n, line in enumerate(built[3].split("\n")):
            cv2.putText(vis, line, (212, y0 + 24 + 24 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        if bad_layout:
            cv2.putText(vis, bad_layout, (212, y0 + 96), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 255), 1, cv2.LINE_AA)
        keys = "drag a point = move   " + ("a = accept   " if built[0] is not None and not bad_layout else "") + "r = back to marking   q = quit"
        cv2.putText(vis, keys, (212, y0 + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.imshow(WIN, vis)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("a") and built[0] is not None and not bad_layout and not dirty[0] and drag[0] is None:
            if preview_out:
                cv2.imwrite(preview_out, built[2])
            return "accept", points, built
        if k == ord("r"):
            return "redo", points, built
        if k in (ord("q"), 27):
            return "quit", points, built


def draw_errors(img, H, points, lens=PLAIN) -> None:
    """Each marked point, its place in the fit and its error in px (green, orange over WARN_PX, red over LIMIT_PX)."""
    for p, e in zip(points, reprojection_px(H, points, lens)):
        col = (0, 0, 255) if e > LIMIT_PX else (0, 165, 255) if e > WARN_PX else (0, 255, 0)
        at = tuple(int(round(v)) + o for v, o in zip(p["img"], PAD))
        q = to_native(to_image(H, p["field"]), lens) + np.array(PAD[:2])
        if np.all(np.isfinite(q)) and np.abs(q).max() < 5000:
            cv2.line(img, at, tuple(int(round(float(v))) for v in q), col, 1, cv2.LINE_AA)
        cv2.drawMarker(img, at, col, cv2.MARKER_CROSS, 12, 1)
        text = (at[0] + 6, at[1] - 6)
        cv2.putText(img, f"{p['label']} {e:.1f}", text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, f"{p['label']} {e:.1f}", text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)


def draw_walls(img, H, walls, lens=PLAIN) -> None:
    """Wall points (diamonds) with their distance from the drawn wall foot."""
    for w, e in zip(walls, np.abs(wall_errors_px(H, walls, lens))):
        col = (0, 0, 255) if e > LIMIT_PX else (0, 165, 255) if e > WARN_PX else (0, 255, 0)
        at = tuple(int(round(v)) + o for v, o in zip(w["img"], PAD))
        cv2.drawMarker(img, at, col, cv2.MARKER_DIAMOND, 9, 1)
        cv2.putText(img, f"{w['label'][5:]} {e:.1f}", (at[0] + 6, at[1] + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)


def build_preview(plate, points, band, axis_clicks=None, layout="full", walls=()):
    """Fit the points and render the check picture. Returns (fit or None, camera or None, preview image, message,
    labels to re-mark, HIVE axle check or None)."""
    try:
        fit = fit_marked(points, Lens(0.0, *LAYOUTS[layout]), walls)
    except MarkError as e:
        img = padded(plate)
        if e.H is not None:
            img = render_check(plate, np.array(e.H), None, marked=points, lens=e.lens, pad=PAD)
            draw_errors(img, np.array(e.H), points, e.lens)
            draw_walls(img, np.array(e.H), walls, e.lens)
        return None, None, img, "REFUSED: " + str(e), e.labels, None
    H, lens = np.array(fit["H"]), lens_of(fit)
    cam = camera_for_floor_h(H, plate.shape[:2])
    chk = hive_check(cam["params"] if cam else None, axis_clicks or {}, plate.shape[:2], lens)
    trials = axle_by_layout(plate, points, axis_clicks or {}, walls)
    axle = f"  HIVE axle max {chk['max_err_px']:.1f} px / {chk['max_err_in_height']:.1f} in height" if chk else ""
    msg = (f"{len(points)} points  median {fit['median_error_px']:.1f} px / {fit['median_error_in']:.2f} in  max {fit['max_error_px']:.1f} px / {fit['max_error_in']:.2f} in"
           f"{'' if cam else '  (NO CAMERA: HIVE not drawn)'}{axle}{f'  lens k {lens.k:+.3f} (sd {fit["lens_k_sd"]:.3f})' if lens.k else ''}"
           f"\nlayout {layout}" + ("   pivot error by layout: " + "  ".join(f"{s}: {e:.0f} px" for s, e in trials.items()) + "   (about 10 px is normal)" if trials else ""))
    img = render_check(plate, H, cam["params"] if cam else None, marked=points, lens=lens, pad=PAD)
    draw_errors(img, H, points, lens)
    draw_walls(img, H, walls, lens)
    for r in (chk or {}).get("points", []):
        cv2.drawMarker(img, tuple(int(round(v)) + o for v, o in zip(r["img"], PAD)), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 12, 2)
        cv2.drawMarker(img, tuple(int(round(v)) + o for v, o in zip(r["projected"], PAD)), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
    return fit, cam, img, msg, [], chk


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--event", required=True)
    ap.add_argument("--day", required=True, help="YYYY-MM-DD of the matches this reference serves")
    ap.add_argument("--view", required=True, help="camera view / field name, e.g. fieldA, main, left")
    ap.add_argument("--plate", required=True, help="1280x720 median plate image")
    ap.add_argument("--by", required=True, help="who marked it (marked_by)")
    ap.add_argument("--plate-source", required=True, help="where the plate comes from (clip, command)")
    ap.add_argument("--band", default="0,170", type=parse_band, help="overlay bar rows b0,b1 of the plate (default 0,170: bar at the top)")
    ap.add_argument("--extra-events", default="", help="more events this reference also covers, comma separated")
    ap.add_argument("--prefill-model", default=None, help="pose model weights: pre-place points (needs ultralytics; optional)")
    ap.add_argument("--refs", default=str(FIELD_DATA / "refs.json"))
    ap.add_argument("--plates-dir", default=None, help="default: ref_plates next to --refs")
    ap.add_argument("--replace", action="store_true", help="overwrite an existing reference of the same name")
    ap.add_argument("--points-json", default=None, help="no window: label -> [x, y] clicks from this file")
    ap.add_argument("--layout", default="full", choices=sorted(LAYOUTS), help="how the overlay shows the feed (lens.LAYOUTS); the preview shows the pivot error of each")
    ap.add_argument("--start-clicks", default=None, help="window: start with these clicks placed (label -> [x, y] file)")
    ap.add_argument("--start-at", default=None, help="with --start-clicks: begin at this label")
    ap.add_argument("--preview-out", default=None, help="also write the preview image here")
    ap.add_argument("--accept", action="store_true", help="with --points-json: accept without asking")
    ap.add_argument("--mirrored", action="store_true", help="the feed is mirrored left to right (the BIOBUZZ sign reads backwards); stored, and clips go manual")
    ap.add_argument("--labels", default=None, help="ask these floor points (comma separated) instead of the short list, e.g. when the bar hides the near half")
    ap.add_argument("--full", action="store_true", help="ask every catalogue point (with tape corners) instead of the short list (14 + 3 axle)")
    a = ap.parse_args(argv)

    plate = cv2.imread(a.plate)
    if plate is None or plate.shape[:2] != (720, 1280):
        print(f"plate must be a readable 1280x720 image, got {None if plate is None else plate.shape}", file=sys.stderr)
        return 2
    rows_from_band(a.band)  # refuses a band in the middle of the frame
    refs_path = Path(a.refs)
    plates_dir = Path(a.plates_dir) if a.plates_dir else refs_path.parent / "ref_plates"
    name = f"{a.event}_{a.day}_{a.view}"
    dest = plates_dir / f"{name}.png"
    if (dest.exists() or name in [r["name"] for r in json.loads(refs_path.read_text())["refs"]]) and not a.replace:
        print(f"{name} already exists (plate or refs.json entry); use --replace to overwrite", file=sys.stderr)
        return 2

    prefill = {}
    if a.prefill_model:
        from ftc_stats.field.init_pose import predict_h_init
        H0, info = predict_h_init(plate, a.prefill_model, band=a.band)
        print("prefill:", "none (" + str(info.get("reason")) + ")" if H0 is None else f"{info['inliers']} keypoints")
        if H0 is not None:
            prefill = prefill_clicks(H0, plate.shape[:2], rows_from_band(a.band))

    if a.mirrored and (set(json.loads(Path(a.points_json).read_text())) & set(TAPE) if a.points_json else a.labels and set(a.labels.split(",")) & set(TAPE)):
        print("tape points are not usable on a mirrored feed", file=sys.stderr)
        return 2
    if a.points_json:
        raw = json.loads(Path(a.points_json).read_text())
        floor, axis = split_clicks({k: tuple(v) for k, v in raw.items()})
        points, walls = make_points(floor), make_walls(raw)
        fit, cam, img, msg, _, chk = build_preview(plate, points, a.band, axis, a.layout, walls)
        print(msg)
        if a.preview_out:
            cv2.imwrite(a.preview_out, img)
        if fit is None:
            return 1
        if not a.accept:
            return 0
    else:
        labels = [l for l, _ in CATALOGUE] if a.full else list(SHORT_LABELS)
        if a.labels:
            labels = a.labels.split(",")
            if set(labels) - set(FIELD_OF) or len(set(labels)) != len(labels):
                print(f"bad --labels: unknown {sorted(set(labels) - set(FIELD_OF))} or repeated", file=sys.stderr)
                return 2
        labels += [l for l in ([] if a.mirrored else TAPE_LABELS) if l not in labels]
        sess = Session(prefill, labels=labels + WALL_LABELS + BEAM_LABELS)
        if a.start_clicks:
            sess.clicks = {k: (float(v[0]), float(v[1])) for k, v in json.loads(Path(a.start_clicks).read_text()).items()}
            if set(sess.clicks) - set(sess.labels):
                print(f"unknown labels in {a.start_clicks}: {sorted(set(sess.clicks) - set(sess.labels))}", file=sys.stderr)
                return 2
            sess.i = next((i for i, l in enumerate(sess.labels) if l not in sess.clicks), len(sess.labels))
        if a.start_at:
            if a.start_at not in sess.labels:
                print(f"--start-at {a.start_at}: not a label of this run", file=sys.stderr)
                return 2
            sess.goto(a.start_at)
        while True:
            if mark_in_window(plate, sess, a.band) == "quit":
                print("quit: nothing written")
                return 1
            ans, points, (fit, cam, img, msg, bad, chk) = preview_in_window(plate, sess, a.band, a.preview_out, a.layout)
            if ans == "quit":
                print("quit: nothing written")
                return 1
            if ans == "accept":
                walls = make_walls(sess.clicks)
                break
            if bad:
                sess.goto(bad[0])
            else:
                sess.back()

    plates_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.plate, dest)
    cv2.imwrite(str(plates_dir / f"{name}_check.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    entry = make_entry(event=a.event, day=a.day, view=a.view, plate_rel=f"{plates_dir.name}/{name}.png", points=points, band=a.band,
                       marked_by=a.by, plate_source=a.plate_source, extra_events=[e for e in a.extra_events.split(",") if e],
                       hive_check=chk, base=Lens(0.0, *LAYOUTS[a.layout]), mirrored=a.mirrored, walls=walls)
    append_ref(refs_path, entry, replace=a.replace)
    print(f"wrote {dest}, {name}_check.jpg and the entry {name} in {refs_path} ({len(points)} points, median {fit['median_error_px']:.1f} px)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
