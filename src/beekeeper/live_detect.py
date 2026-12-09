"""I4 part 1: per-frame robot and person detection, the same functions and rules as the frozen batch.

Robot detection = `ftc_stats.track.detect.detect_clip` per frame: the same `field_mask` (zero outside the field),
`predict_batch` (same conf, NMS, imgsz) and `classify_box`. Person detection = `track.people.detect_people_clip`:
the full unmasked frame, class 0, same conf and imgsz. Only the batch size differs (live: small batches for low
delay). Whether the batch size changes boxes is measured, not assumed (tests/live/test_live_detect.py).
No frozen file is edited.
"""
from __future__ import annotations

import numpy as np

from ftc_stats.field import camera, params
from ftc_stats.field.lens import lens_of
from ftc_stats.track import detect as D
from ftc_stats.track.people import PERSON_CONF

CANVAS = D.CANVAS


class LiveDetector:
    """Holds the registration-dependent parts (H, P, lens, mask) and the two models."""

    def __init__(self, reg: dict, det_model, person_model=None, *, p: params.FieldParams | None = None,
                 device: str | None = None):
        if reg.get("status") != "ok" or reg.get("H") is None:
            raise ValueError(f"registration is not ok: {reg.get('reason')}")
        self.p = p if p is not None else params.load_params()
        self.reg = reg
        self.H = np.asarray(reg["H"], dtype=np.float64)
        cam = np.asarray(reg["camera"]["params"], dtype=np.float64)
        self.P = camera.camera_matrix(cam, (CANVAS[1], CANVAS[0]))
        self.lens = lens_of(reg)
        self.mask = D.field_mask(reg, self.p)
        self.det_model, self.person_model, self.device = det_model, person_model, device

    def detect(self, items: list[tuple[float, float, np.ndarray]], *, people_sel: list[int] | None = None):
        """items: (match_t, pts, bgr). Returns (det_samples, people_samples).

        people_sel: indices of `items` that get person detection (None = all: the batch rule; a subset = load shedding).

        Sample layout and rounding are those of detect_clip and detect_people_clip (t to 4 decimals, pts to 4).
        """
        if not items:
            return [], []
        masked = []
        for _t, _pts, bgr in items:
            m = bgr.copy()
            m[self.mask == 0] = 0
            masked.append(m)
        det_out = []
        for (mt, pts, _), (confs, boxes) in zip(items, D.predict_batch(self.det_model, masked, device=self.device)):
            dets = []
            for c, b in zip(confs, boxes):
                info = D.classify_box(b, self.H, self.P, self.lens)
                info["conf"] = round(float(c), 3)
                dets.append(info)
            det_out.append({"t": round(mt, 4), "pts": round(pts, 4), "dets": dets})
        ppl_out = []
        sel = list(range(len(items))) if people_sel is None else list(people_sel)
        if sel and self.person_model is not None:
            dev = D.pick_device(self.device)
            preds = self.person_model.predict([items[i][2] for i in sel], imgsz=D.DEFAULT_IMGSZ, conf=PERSON_CONF,
                                              classes=[0], verbose=False, device=dev)
            for i, pr in zip(sel, preds):
                mt = items[i][0]
                bx = [[round(v, 1) for v in b] + [round(float(c), 3)]
                      for b, c in zip(pr.boxes.xyxy.tolist(), pr.boxes.conf.tolist())]
                ppl_out.append({"t": round(mt, 4), "boxes": bx})
        return det_out, ppl_out


def det_equal(live: list[dict], batch: list[dict], pts_shift: float = 0.0) -> tuple[bool, str]:
    """Strict equality of detection samples: t, pts (live pts minus `pts_shift`, to 3 decimals: the .ts container
    adds a constant offset to the mp4 clock) and every det field (box, tag, conf, fx, fy, wr, hr, ...)."""
    if len(live) != len(batch):
        return False, f"sample count {len(live)} != {len(batch)}"
    for i, (a, b) in enumerate(zip(live, batch)):
        if a["dets"] != b["dets"] or a["t"] != b["t"] or abs(a["pts"] - pts_shift - b["pts"]) > 1.1e-3:
            return False, f"sample {i} (t={b.get('t')}) differs"
    return True, "equal"
