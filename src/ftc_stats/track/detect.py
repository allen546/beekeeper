"""Stage 3a: 1-class robot detection with 3D 18x18x18 in cube size tagging (ok | merged | small | out).

Ported cleanly from archive scratch/robotgt/detect_clip.py (2026-11-28) with:
- streaming `clip_reader.iter_frames` at 1280x720 (eliminates 1080p failures E6 and seek drift E9)
- exact `match_t_s` timestamps instead of frame-index math
- class-agnostic NMS on both YOLO (.pt) and RF-DETR (.pth) paths (audit D4)
- explicit overlay_band via `ftc_stats.field.params` (no global _ROWS)
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from ftc_stats.clip_reader import iter_frames
from ftc_stats.field.lens import PLAIN, Lens, lens_of, mask_to_native, to_native, to_straight
from ftc_stats.field import camera, geometry, params, register

CANVAS = (1280, 720)
CUBE_HALF_IN = 9.0  # FTC R102 18 x 18 x 18 in starting cube
CUBE_H_IN = 18.0
DEFAULT_CONF = 0.15  # keep low-conf boxes so 3D size tagger + MILP tracker decide
DEFAULT_IOU_NMS = 0.65
DEFAULT_IMGSZ = 960
DEFAULT_RFDETR_RES = 896


def proj_cube_wh(
    P: np.ndarray,
    fx: float,
    fy: float,
    half_xy: float = CUBE_HALF_IN,
    height: float = CUBE_H_IN,
    lens: Lens = PLAIN,
) -> tuple[float, float]:
    """Expected 2D pixel (width, height) of an 18x18x18 in cube resting on Z=0 centered at (fx, fy)."""
    pts = np.array(
        [[fx + dx, fy + dy, z]
         for dx in (-half_xy, half_xy)
         for dy in (-half_xy, half_xy)
         for z in (0.0, height)],
        dtype=np.float64,
    )
    uv = to_native(camera._project3(P, pts), lens)
    return float(uv[:, 0].max() - uv[:, 0].min()), float(uv[:, 1].max() - uv[:, 1].min())


def classify_box(b: list[float], H: np.ndarray, P: np.ndarray, lens: Lens = PLAIN) -> dict:
    """Map a 1280x720 xyxy box to floor (fx, fy) in inches, 3D cube size ratios (wr, hr), and tag."""
    x1, y1, x2, y2 = (float(v) for v in b)
    bw, bh = x2 - x1, y2 - y1
    clipped = y2 >= 715.0
    fx_edge, fy_edge = geometry.to_field(H, to_straight([(x1 + x2) / 2.0, min(y2, 718.0)], lens))
    # Bottom edge touches near face of robot -> shift +9 in along +Y toward field center.
    fx, fy = float(fx_edge), float(fy_edge + CUBE_HALF_IN)
    ew, eh = proj_cube_wh(P, fx, fy, lens=lens)
    wr = bw / max(ew, 1.0)
    hr = bh / max(eh, 1.0)

    if abs(fx) > 78.0 or fy < -76.0 or fy > 80.0:
        tag = "out"
    elif (wr < 0.48 and hr < 0.55) or wr < 0.28 or (hr < 0.34 and not clipped):
        tag = "small"
    elif wr >= 1.15 or (hr >= 1.02 and not clipped):
        tag = "merged"
    else:
        tag = "ok"

    return {
        "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
        "fx": round(fx, 1),
        "fy": round(fy, 1),
        "wr": round(wr, 2),
        "hr": round(hr, 2),
        "ew": round(ew, 1),
        "eh": round(eh, 1),
        "tag": tag,
        "clipped": clipped,
    }


def nms(confs: list[float], boxes: list[list[float]], thr: float = DEFAULT_IOU_NMS) -> tuple[list[float], list[list[float]]]:
    """Class-agnostic greedy NMS (used on RF-DETR outputs too; audit D4)."""
    def _iou(a: list[float], b: list[float]) -> float:
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        if inter <= 0.0:
            return 0.0
        area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / max(area, 1e-9)

    keep: list[int] = []
    for i in sorted(range(len(confs)), key=lambda idx: -confs[idx]):
        if all(_iou(boxes[i], boxes[j]) < thr for j in keep):
            keep.append(i)
    return [confs[i] for i in keep], [boxes[i] for i in keep]


def pick_device(device: str | None = None) -> str:
    if device:
        return device
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_detector(weights: str | Path, *, rfdetr_res: int = DEFAULT_RFDETR_RES):
    """Load YOLO (.pt) or RF-DETR Base (.pth)."""
    w = Path(weights)
    if not w.exists():
        raise FileNotFoundError(w)
    if w.suffix == ".pth":
        from rfdetr import RFDETRBase
        return RFDETRBase(resolution=rfdetr_res, pretrain_weights=str(w))
    from ultralytics import YOLO
    return YOLO(str(w))


def predict_batch(
    model,
    imgs_bgr: list[np.ndarray],
    *,
    conf: float = DEFAULT_CONF,
    iou_nms: float = DEFAULT_IOU_NMS,
    imgsz: int = DEFAULT_IMGSZ,
    device: str | None = None,
) -> list[tuple[list[float], list[list[float]]]]:
    """Run batch inference -> per-frame (confs, xyxy boxes) with NMS applied."""
    if hasattr(model, "predict") and type(model).__name__ == "YOLO":
        dev = pick_device(device)
        preds = model.predict(imgs_bgr, imgsz=imgsz, conf=conf, iou=iou_nms, verbose=False, device=dev)
        return [(r.boxes.conf.tolist(), r.boxes.xyxy.tolist()) for r in preds]
    from PIL import Image
    pil_imgs = [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in imgs_bgr]
    ds = model.predict(pil_imgs, threshold=conf)
    ds = ds if isinstance(ds, list) else [ds]
    return [nms(d.confidence.tolist(), d.xyxy.tolist(), iou_nms) for d in ds]


def field_mask(field_reg: dict, p: params.FieldParams) -> np.ndarray:
    """The detector's input mask at CANVAS size (uint8, 0 = blacked out). Detection and training frames both use it."""
    H = np.asarray(field_reg["H"], dtype=np.float64)
    band = tuple(field_reg["overlay_band"]) if field_reg.get("overlay_band") else None
    rows = params.rows_from_band(band, CANVAS[1])
    lens = lens_of(field_reg)
    mask = register.build_field_mask(H, (CANVAS[1], CANVAS[0]), rows if lens == PLAIN else (0, None), p)
    mask = mask_to_native(mask, lens)
    if lens != PLAIN:  # the bar rows are native rows
        lo, hi = params.lohi(rows, CANVAS[1])
        mask[:lo], mask[hi:] = 0, 0
    return cv2.dilate(mask, np.ones((31, 31), np.uint8))


def detect_clip(
    clip_path: str | Path,
    match_start_s: float,
    field_reg: dict,
    model,
    *,
    fps: float = 12.5,
    t_start: float = -1.0,
    t_end: float = 160.5,
    batch_size: int = 16,
    conf: float = DEFAULT_CONF,
    iou_nms: float = DEFAULT_IOU_NMS,
    imgsz: int = DEFAULT_IMGSZ,
    device: str | None = None,
    field_params: params.FieldParams | None = None,
) -> dict:
    """Detect robots across a match clip at 1280x720 and return structured per-timestamp detections."""
    t0 = time.time()
    p = field_params if field_params is not None else params.load_params()
    H = np.asarray(field_reg["H"], dtype=np.float64)
    cam = np.asarray(field_reg["camera"]["params"], dtype=np.float64)
    P = camera.camera_matrix(cam, (CANVAS[1], CANVAS[0]))
    lens = lens_of(field_reg)
    mask = field_mask(field_reg, p)

    samples_out: list[dict] = []
    counts: dict[str, int] = {}
    batch_imgs: list[np.ndarray] = []
    batch_ts: list[tuple[float, float]] = []

    def _flush() -> None:
        if not batch_imgs:
            return
        for (mt, pts), (confs, boxes) in zip(
            batch_ts,
            predict_batch(model, batch_imgs, conf=conf, iou_nms=iou_nms, imgsz=imgsz, device=device),
        ):
            dets = []
            for c, b in zip(confs, boxes):
                info = classify_box(b, H, P, lens)
                info["conf"] = round(float(c), 3)
                counts[info["tag"]] = counts.get(info["tag"], 0) + 1
                dets.append(info)
            samples_out.append({"t": round(mt, 4), "pts": round(pts, 4), "dets": dets})
        batch_imgs.clear()
        batch_ts.clear()

    for fs in iter_frames(clip_path, match_start_s, t_start=t_start, t_end=t_end, fps=fps, size=CANVAS):
        masked = fs.bgr.copy()
        masked[mask == 0] = 0
        batch_imgs.append(masked)
        batch_ts.append((fs.match_t_s, fs.clip_pts_s))
        if len(batch_imgs) >= batch_size:
            _flush()
    _flush()

    return {
        "fps_target": fps,
        "t_window": [t_start, t_end],
        "n_samples": len(samples_out),
        "tag_counts": counts,
        "elapsed_s": round(time.time() - t0, 2),
        "samples": samples_out,
    }
