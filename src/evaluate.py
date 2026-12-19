# -*- coding: utf-8 -*-
"""COCO-style detection evaluation (AP, AP50, AP75, AP_s/m/l, per-class AP).

Implemented locally so the experiments do not depend on pycocotools. The protocol follows
COCO: IoU thresholds 0.50:0.05:0.95, max 100 detections per image per class, 101-point
precision interpolation, and area ranges for small/medium/large.
"""
import os, json, argparse
import numpy as np
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
LBL_DIR = os.path.join(ROOT, "data", "VisDrone2019-DET-val", "labels")
IMG_DIR = os.path.join(ROOT, "data", "VisDrone2019-DET-val", "images")
CLASSES = ["person", "car", "two-wheeler"]
IOU_THRESHOLDS = np.arange(0.5, 1.0, 0.05)

def load_gt(limit=0):
    gt = {}
    files = sorted(f for f in os.listdir(IMG_DIR) if f.endswith(".jpg"))
    if limit:
        files = files[:limit]
    for f in files:
        im = Image.open(os.path.join(IMG_DIR, f))
        W, H = im.size
        rows = []
        p = os.path.join(LBL_DIR, f[:-4] + ".txt")
        if os.path.exists(p):
            with open(p) as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    c = int(float(parts[0])); xc, yc, w, h = map(float, parts[1:5])
                    x1 = (xc - w / 2) * W; y1 = (yc - h / 2) * H
                    x2 = (xc + w / 2) * W; y2 = (yc + h / 2) * H
                    rows.append((c, x1, y1, x2, y2))
        gt[f] = np.array(rows, dtype=np.float32).reshape(-1, 5)
    return gt

def box_iou(a, b):
    # a: (N,4), b: (M,4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)

def ap_from_records(records, n_gt, iou_thr):
    """records: list of (score, image_index, det_index, tp/fp/ignore, tps_all, fps_all)"""
    pass

def evaluate(gt, preds, area_range=None, max_det=100, verbose=False):
    """Return dict with per-class and mean metrics."""
    # Build GT arrays per category and image; mark ignore by area range
    cat_gts = {c: {} for c in range(3)}
    area_all = [a for a in area_range] if area_range else [0, 1e12]
    for f, rows in gt.items():
        for c in range(3):
            b = rows[rows[:, 0] == c][:, 1:5] if len(rows) else np.zeros((0, 4), np.float32)
            areas = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) if len(b) else np.zeros(0)
            ignore = (areas < area_all[0]) | (areas >= area_all[1])
            cat_gts[c][f] = (b, ignore, areas)
    img_list = list(gt.keys())
    img_to_idx = {f: i for i, f in enumerate(img_list)}
    # Metrics by category and IoU
    metrics = {}
    all_aps = []
    all_aps50 = []
    all_aps75 = []
    all_ars = []
    for c in range(3):
        # Prepare detections per image (limit to max_det after filtering by conf>=0)
        dets = []  # (score, img_idx, tp at each iou? no compute per threshold)
        det_boxes = []
        det_imgs = []
        det_scores = []
        for f in img_list:
            p = preds.get(f, [])
            if len(p) == 0:
                continue
            p = np.array(p, dtype=np.float32)
            p = p[p[:, 5] == c]
            if len(p) == 0:
                continue
            p = p[np.argsort(-p[:, 4])][:max_det]
            det_boxes.append(p[:, :4]); det_scores.append(p[:, 4]); det_imgs.extend([img_to_idx[f]] * len(p))
        if det_boxes:
            det_boxes = np.concatenate(det_boxes, axis=0)
            det_scores = np.concatenate(det_scores, axis=0)
            det_imgs = np.array(det_imgs)
        else:
            det_boxes = np.zeros((0, 4), np.float32); det_scores = np.zeros(0); det_imgs = np.zeros(0, int)
        # precompute IoU between each detection and all GTs of that image
        # For efficiency, precompute per image arrays once
        det_idx_by_img = {}
        for di, ii in enumerate(det_imgs):
            det_idx_by_img.setdefault(int(ii), []).append(di)
        # total GT
        n_gt = 0
        for f in img_list:
            b, ign, _ = cat_gts[c][f]
            n_gt += int((~ign).sum())
        # For each threshold
        aps = []
        for ti, thr in enumerate(IOU_THRESHOLDS):
            tp = np.zeros(len(det_boxes), dtype=np.int8)
            fp = np.zeros(len(det_boxes), dtype=np.int8)
            ign_det = np.zeros(len(det_boxes), dtype=bool)
            for ii in range(len(img_list)):
                f = img_list[ii]
                if ii not in det_idx_by_img:
                    continue
                db = det_boxes[det_idx_by_img[ii]]
                gb, gign, _ = cat_gts[c][f]
                if len(gb) == 0:
                    fp[det_idx_by_img[ii]] = 1
                    continue
                ious = box_iou(db, gb)
                matched = np.zeros(len(gb), dtype=bool)
                # detections already sorted by score per image; but global order preserved? We sorted per image only, not globally. For matching greedy by score within image is fine. For AP we sort globally later.
                order = np.argsort(-det_scores[det_idx_by_img[ii]])
                for k in order:
                    di = det_idx_by_img[ii][k]
                    row = ious[k].copy()
                    row[matched] = -1
                    j = int(np.argmax(row)) if len(row) else -1
                    if j >= 0 and row[j] >= thr:
                        if gign[j]:
                            ign_det[di] = True
                        else:
                            tp[di] = 1
                            matched[j] = True
                    else:
                        fp[di] = 1
            # Remove ignored detections
            keep = ~ign_det
            sc = det_scores[keep]
            tp_c = tp[keep].astype(np.float64)
            fp_c = fp[keep].astype(np.float64)
            order = np.argsort(-sc)
            tp_c = tp_c[order]; fp_c = fp_c[order]
            tp_sum = np.cumsum(tp_c)
            fp_sum = np.cumsum(fp_c)
            rec = tp_sum / max(1.0, n_gt)
            prec = tp_sum / np.maximum(1.0, tp_sum + fp_sum)
            mrec = np.concatenate([[0.0], rec, [1.0]])
            mpre = np.concatenate([[0.0], prec, [0.0]])
            for i in range(len(mpre) - 2, -1, -1):
                mpre[i] = max(mpre[i], mpre[i + 1])
            q = np.linspace(0, 1, 101)
            aps.append(float(np.mean(np.interp(q, mrec, mpre))))
            if abs(thr - 0.5) < 1e-6:
                ar = float(rec.max()) if len(rec) else 0.0
            if ti == 0:
                ap50 = aps[-1]
            if abs(thr - 0.75) < 1e-6:
                ap75 = aps[-1]
        metrics[CLASSES[c]] = {
            "AP": float(np.mean(aps)), "AP50": ap50, "AP75": ap75,
            "AR100": ar, "n_gt": n_gt, "n_det": int(len(det_boxes)),
        }
        all_aps.append(metrics[CLASSES[c]]["AP"]); all_aps50.append(ap50); all_aps75.append(ap75); all_ars.append(ar)
    res = {
        "AP": float(np.mean(all_aps)), "AP50": float(np.mean(all_aps50)),
        "AP75": float(np.mean(all_aps75)), "AR100": float(np.mean(all_ars)),
        "per_class": metrics,
    }
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--max-det", type=int, default=100)
    args = ap.parse_args()
    with open(args.pred) as f:
        data = json.load(f)
    preds = data["predictions"]
    gt = load_gt()
    gt = {f: v for f, v in gt.items() if f in preds}
    missing = [f for f in gt if f not in preds]
    if missing:
        raise SystemExit(f"missing predictions for {len(missing)} images")
    res = {"prediction_meta": data.get("meta", {})}
    res["all"] = evaluate(gt, preds, None, args.max_det)
    res["small"] = evaluate(gt, preds, [0, 32 * 32], args.max_det)
    res["medium"] = evaluate(gt, preds, [32 * 32, 96 * 96], args.max_det)
    res["large"] = evaluate(gt, preds, [96 * 96, 1e12], args.max_det)
    text = json.dumps(res, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)

if __name__ == "__main__":
    main()
