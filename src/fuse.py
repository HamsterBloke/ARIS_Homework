# -*- coding: utf-8 -*-
"""Fuse detections from multiple prediction files with class-wise NMS or weighted box fusion."""
import os, json, argparse
import numpy as np
import torch
from torchvision.ops import nms
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
IMG_DIR = os.path.join(ROOT, "data", "VisDrone2019-DET-val", "images")

def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0]); yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2]); yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)

def nms_fuse(arr, thr, max_det=300):
    out = []
    for c in [0, 1, 2]:
        b = arr[arr[:, 5] == c]
        if len(b) == 0: continue
        keep = nms(torch.from_numpy(b[:, :4]), torch.from_numpy(b[:, 4]), thr).numpy()
        out.append(b[keep])
    if not out:
        return np.zeros((0, 6), np.float32)
    out = np.concatenate(out)
    return out[np.argsort(-out[:, 4])[:max_det]]

def wbf_fuse(arr, iou_thr=0.55, max_det=300, score_mode="mean", support_bonus=0.0, n_views=1):
    """arr: Nx6 [x1,y1,x2,y2,score,cls]. Returns Nx6.

    Weighted boxes fusion with incremental cluster statistics. The fused box is the
    score-weighted mean; the fused confidence is the mean/cluster score shrunk by cluster size.
    """
    out = []
    for c in [0, 1, 2]:
        b = arr[arr[:, 5] == c]
        if len(b) == 0: continue
        b = b[np.argsort(-b[:, 4])]
        reps = np.zeros((0, 4), np.float32)
        sum_wb = np.zeros((0, 4), np.float64)
        sum_w = np.zeros((0,), np.float64)
        scores_all = []
        counts = []
        for row in b:
            score = float(row[4])
            w = max(score, 1e-6)
            if len(reps):
                ious = iou_matrix(row[None, :4], reps)[0]
                j = int(np.argmax(ious))
                if ious[j] >= iou_thr:
                    sum_wb[j] += w * row[:4]
                    sum_w[j] += w
                    reps[j] = (sum_wb[j] / sum_w[j]).astype(np.float32)
                    scores_all[j].append(score)
                    counts[j] += 1
                    continue
            reps = np.concatenate([reps, row[None, :4]], axis=0)
            sum_wb = np.concatenate([sum_wb, (w * row[:4])[None, :]], axis=0)
            sum_w = np.concatenate([sum_w, [w]])
            scores_all.append([score])
            counts.append(1)
        for j in range(len(reps)):
            scores = np.array(scores_all[j], dtype=np.float32)
            if score_mode == "mean":
                score = float(scores.mean())
            elif score_mode == "max":
                score = float(scores.max())
            else:
                score = float(np.average(scores, weights=np.maximum(scores, 1e-6)))
            score *= min(len(scores), 3) / 3.0
            if support_bonus > 0:
                score *= 1.0 + support_bonus * min(1.0, len(scores) / max(1, n_views))
            out.append(np.array([*reps[j], score, c], dtype=np.float32))
    if not out:
        return np.zeros((0, 6), np.float32)
    out = np.stack(out)
    return out[np.argsort(-out[:, 4])[:max_det]]

def sawbf_fuse(arr, iou_thr=0.55, max_det=300, gamma=1.0, tau=24.0, base_res=640.0,
               support_bonus=0.1, n_views=4, s0=0.5):
    """Scale-aware WBF.

    arr: Nx7 [x1,y1,x2,y2,score,class,source_resolution].
    Each box receives a reliability weight that increases with source resolution for small
    boxes and becomes size-agnostic for large boxes. Final confidence also receives a
    cross-view support bonus. Box geometry is fused with the same weights.
    """
    out = []
    for c in [0, 1, 2]:
        b = arr[arr[:, 5] == c]
        if len(b) == 0: continue
        # order primarily by confidence corrected for resolution
        b = b[np.argsort(-b[:, 4])]
        reps = np.zeros((0, 4), np.float32)
        sum_wb = np.zeros((0, 4), np.float64)
        sum_w = np.zeros((0,), np.float64)
        score_lists = []
        view_sets = []
        for row in b:
            area = max((row[2] - row[0]) * (row[3] - row[1]), 1.0)
            smallness = np.exp(-np.sqrt(area) / tau)
            # Symmetric scale preference: high resolution for tiny boxes, low resolution for large boxes.
            rel = (row[6] / base_res) ** (gamma * (smallness - s0))
            w = max(row[4] * rel, 1e-6)
            placed = False
            if len(reps):
                ious = iou_matrix(row[None, :4], reps)[0]
                j = int(np.argmax(ious))
                if ious[j] >= iou_thr:
                    sum_wb[j] += w * row[:4]
                    sum_w[j] += w
                    reps[j] = (sum_wb[j] / sum_w[j]).astype(np.float32)
                    score_lists[j].append((float(row[4]), float(rel)))
                    view_sets[j].add(int(row[6]))
                    placed = True
            if not placed:
                reps = np.concatenate([reps, row[None, :4]], axis=0)
                sum_wb = np.concatenate([sum_wb, (w * row[:4])[None, :]], axis=0)
                sum_w = np.concatenate([sum_w, [w]])
                score_lists.append([(float(row[4]), float(rel))])
                view_sets.append({int(row[6])})
        for j in range(len(reps)):
            sc = np.array([x[0] for x in score_lists[j]], dtype=np.float32)
            rel = np.array([x[1] for x in score_lists[j]], dtype=np.float32)
            ww = np.maximum(sc * rel, 1e-6)
            score = float(np.average(sc, weights=ww))
            score *= min(len(sc), 3) / 3.0
            support = len(view_sets[j]) / max(1, n_views)
            score *= 1.0 + support_bonus * support
            out.append(np.array([*reps[j], score, c], dtype=np.float32))
    if not out:
        return np.zeros((0, 6), np.float32)
    out = np.stack(out)
    return out[np.argsort(-out[:, 4])[:max_det]]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--method", default="wbf", choices=["nms", "wbf"])
    ap.add_argument("--iou", type=float, default=0.55)
    ap.add_argument("--score-mode", default="mean", choices=["mean", "max", "weighted"])
    ap.add_argument("--support-bonus", type=float, default=0.0)
    ap.add_argument("--sawbf", action="store_true")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=24.0)
    ap.add_argument("--base-res", type=float, default=640.0)
    ap.add_argument("--s0", type=float, default=0.5)
    ap.add_argument("--highres-max-area", type=float, default=1e12)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data = [json.load(open(p)) for p in args.inputs]
    weights = args.weights or [1.0] * len(data)
    sizes = {f: Image.open(os.path.join(IMG_DIR, f)).size for f in data[0]["predictions"]}
    files = sorted(data[0]["predictions"].keys())
    fused = {}
    for f in files:
        arrs = []
        W, H = sizes[f]
        for d, w in zip(data, weights):
            p = np.array(d["predictions"].get(f, []), dtype=np.float32)
            if len(p) == 0: continue
            p[:, 4] *= w
            if args.sawbf:
                src_res = float(d.get("meta", {}).get("full_imgsz", 640))
                if src_res > 640 and args.highres_max_area < 1e11:
                    areas = (p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1])
                    p = p[areas < args.highres_max_area]
                p = np.concatenate([p, np.full((len(p), 1), src_res, np.float32)], axis=1)
            arrs.append(p)
        if arrs:
            arr = np.concatenate(arrs)
            if args.sawbf:
                kept = sawbf_fuse(arr, args.iou, gamma=args.gamma, tau=args.tau,
                                  base_res=args.base_res, support_bonus=args.support_bonus,
                                  n_views=len(data), s0=args.s0)
            elif args.method == "nms":
                kept = nms_fuse(arr, args.iou)
            else:
                kept = wbf_fuse(arr, args.iou, score_mode=args.score_mode, support_bonus=args.support_bonus, n_views=len(data))
        else:
            kept = np.zeros((0, 6), np.float32)
        fused[f] = kept.tolist()
    meta = vars(args)
    meta["sources"] = args.inputs
    meta["n_sources"] = len(data)
    json.dump({"meta": meta, "predictions": fused}, open(args.out, "w"))

if __name__ == "__main__":
    main()
