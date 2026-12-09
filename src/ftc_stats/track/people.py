"""Person boxes per sample, for the hidden-robot pass (tracker plan step 3).

Stock COCO Ultralytics model, class 0 (person) only, on the full 1280x720 frame (no field mask: referees and
drive teams stand at the field edge). Same frame times as detect.detect_clip (iter_frames, fps 12.5,
t -1.0 to 160.5), so samples line up with det.json by `t`.

Speed (docs/measurements/2026-12-06-tracker-step0.md): yolo11n, 960 px, MPS, M1 Pro: 26.9 s model time for
1,614 frames, one run.
"""
from __future__ import annotations

import time
from pathlib import Path

from ftc_stats.clip_reader import iter_frames

from .detect import CANVAS, DEFAULT_IMGSZ, pick_device

PERSON_CONF = 0.25
DEFAULT_PERSON_WEIGHTS = "work/weights/yolo11n.pt"  # Ultralytics v8.3.0 release, SHA-256 0ebbc80d...644ee1


def detect_people_clip(
    clip_path: str | Path,
    match_start_s: float,
    model,
    *,
    fps: float = 12.5,
    t_start: float = -1.0,
    t_end: float = 160.5,
    batch_size: int = 8,
    conf: float = PERSON_CONF,
    imgsz: int = DEFAULT_IMGSZ,
    device: str | None = None,
) -> dict:
    """Return {"samples": [{"t", "boxes": [[x0, y0, x1, y1, conf], ...]}], ...} for one clip."""
    t0 = time.time()
    dev = pick_device(device)
    out: list[dict] = []
    imgs, ts = [], []

    def flush() -> None:
        if not imgs:
            return
        preds = model.predict(imgs, imgsz=imgsz, conf=conf, classes=[0], verbose=False, device=dev)
        for t, p in zip(ts, preds):
            bx = [[round(v, 1) for v in b] + [round(float(c), 3)] for b, c in zip(p.boxes.xyxy.tolist(), p.boxes.conf.tolist())]
            out.append({"t": round(t, 4), "boxes": bx})
        imgs.clear()
        ts.clear()

    for fs in iter_frames(clip_path, match_start_s, t_start=t_start, t_end=t_end, fps=fps, size=CANVAS):
        imgs.append(fs.bgr)
        ts.append(fs.match_t_s)
        if len(imgs) >= batch_size:
            flush()
    flush()
    return {"fps_target": fps, "t_window": [t_start, t_end], "conf": conf, "imgsz": imgsz,
            "n_samples": len(out), "elapsed_s": round(time.time() - t0, 2), "samples": out}
