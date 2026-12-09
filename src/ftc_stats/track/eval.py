"""Strict 1-to-1 IoU evaluation for Stage 3 robot detection (E2) and tracking/identity (E1).

Fixes archive audit D2 (duplicate boxes counted as multiple TPs) and D3 (lenient centre-in-expanded-box
matching + naming tracks from t=0 GT labels):
- Every frame uses 1-to-1 matching at IoU >= iou_thr (default 0.5).
- Detector reports precision, overall recall, and worst-case per-robot recall.
- Tracker evaluates predicted team_id directly against GT team_id (never renames tracks from t=0).
"""
from __future__ import annotations

from collections import defaultdict


def box_iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    area = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / max(area, 1e-9)


def match_one_to_one(gt_boxes: list[list[float]], pred_boxes: list[list[float]], iou_thr: float = 0.5) -> list[tuple[int, int, float]]:
    """Strict 1-to-1 matching by descending IoU (each GT and each prediction used at most once)."""
    pairs = [
        (box_iou(gb, pb), gi, pi)
        for gi, gb in enumerate(gt_boxes)
        for pi, pb in enumerate(pred_boxes)
    ]
    pairs = [p for p in pairs if p[0] >= iou_thr]
    pairs.sort(key=lambda x: -x[0])
    used_g: set[int] = set()
    used_p: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for iou, gi, pi in pairs:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matches.append((gi, pi, iou))
    return matches


def eval_detector(
    gt_frames: dict[str, list[dict]],
    pred_frames: dict[str, list[dict]],
    *,
    iou_thr: float = 0.5,
    conf_thr: float = 0.35,
    exclude_unsure: bool = False,
) -> dict:
    """Evaluate 1-class robot detector across labeled frames.

    gt_frames:   {key: [{"team": str, "box": [x1,y1,x2,y2], "unsure": bool (opt)}, ...]}
    pred_frames: {key: [{"box": [x1,y1,x2,y2], "conf": float}, ...]}
    """
    tp = fp = fn = 0
    per_gt: dict[str, int] = defaultdict(int)
    per_tp: dict[str, int] = defaultdict(int)

    for key, gts in gt_frames.items():
        if exclude_unsure:
            gts = [g for g in gts if not g.get("unsure")]
        preds = [p for p in pred_frames.get(key, []) if float(p.get("conf", 1.0)) >= conf_thr]
        matches = match_one_to_one([g["box"] for g in gts], [p["box"] for p in preds], iou_thr=iou_thr)
        matched_g = {gi for gi, _, _ in matches}
        tp += len(matches)
        fp += len(preds) - len(matches)
        fn += len(gts) - len(matches)
        for gi, g in enumerate(gts):
            tm = str(g.get("team", "unknown"))
            per_gt[tm] += 1
            if gi in matched_g:
                per_tp[tm] += 1

    per_robot = {tm: round(per_tp[tm] / n, 4) for tm, n in sorted(per_gt.items()) if n > 0}
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "iou_thr": iou_thr,
        "conf_thr": conf_thr,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "min_robot_recall": min(per_robot.values()) if per_robot else None,
        "per_robot_recall": per_robot,
    }


def eval_tracks(
    gt_frames: dict[str, list[dict]],
    pred_frames: dict[str, list[dict]],
    *,
    iou_thr: float = 0.5,
    exclude_unsure: bool = False,
) -> dict:
    """Evaluate 4-robot tracker identity strictly against GT team numbers (no t=0 label mapping).

    gt_frames:   {key: [{"team": str, "box": [x1,y1,x2,y2], "unsure": bool (opt)}, ...]}
    pred_frames: {key: [{"team": str, "box": [x1,y1,x2,y2]}, ...]}
    """
    correct = wrong_id = missed = extra_fp = total_gt = 0
    per_gt: dict[str, int] = defaultdict(int)
    per_ok: dict[str, int] = defaultdict(int)
    last_assigned: dict[str, str] = {}
    id_switches = 0

    def _sort_key(k: str):
        try:
            return (0, float(k))
        except ValueError:
            return (1, k)

    for key in sorted(gt_frames, key=_sort_key):
        gts = gt_frames[key]
        if exclude_unsure:
            gts = [g for g in gts if not g.get("unsure")]
        preds = pred_frames.get(key, [])
        matches = match_one_to_one([g["box"] for g in gts], [p["box"] for p in preds], iou_thr=iou_thr)
        matched_g = {gi: pi for gi, pi, _ in matches}
        extra_fp += len(preds) - len(matches)
        for gi, g in enumerate(gts):
            tm = str(g["team"])
            total_gt += 1
            per_gt[tm] += 1
            if gi not in matched_g:
                missed += 1
                continue
            ptm = str(preds[matched_g[gi]]["team"])
            if ptm == tm:
                correct += 1
                per_ok[tm] += 1
            else:
                wrong_id += 1
            if tm in last_assigned and last_assigned[tm] != ptm:
                id_switches += 1
            last_assigned[tm] = ptm

    per_robot = {tm: round(per_ok[tm] / n, 4) for tm, n in sorted(per_gt.items()) if n > 0}
    return {
        "iou_thr": iou_thr,
        "total_gt": total_gt,
        "correct_id": correct,
        "wrong_id": wrong_id,
        "missed": missed,
        "extra_fp": extra_fp,
        "identity_acc": round(correct / total_gt, 4) if total_gt else 0.0,
        "wrong_team_rate": round(wrong_id / total_gt, 4) if total_gt else 0.0,
        "id_switches": id_switches,
        "min_robot_identity": min(per_robot.values()) if per_robot else None,
        "per_robot_identity": per_robot,
    }
