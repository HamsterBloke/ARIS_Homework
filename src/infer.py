# -*- coding: utf-8 -*-
"""Run inference with full-image or tiled views and save detections as JSON."""
import os, json, time, argparse
import numpy as np
from PIL import Image
from ultralytics import YOLO
import torch
from torchvision.ops import nms

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
MODEL = os.path.join(ROOT, "weights", "best.pt")
IMG_DIR = os.path.join(ROOT, "data", "VisDrone2019-DET-val", "images")

def make_tiles(W, H, tile, overlap):
    step = max(1, int(round(tile * (1 - overlap))))
    xs = list(range(0, max(1, W - tile + 1), step))
    ys = list(range(0, max(1, H - tile + 1), step))
    if xs[-1] + tile < W: xs.append(W - tile)
    if ys[-1] + tile < H: ys.append(H - tile)
    return [(x, y, min(W, x + tile), min(H, y + tile)) for y in ys for x in xs]

def predict_boxes(model, im, imgsz, conf, iou, max_det, device="cpu"):
    r = model.predict(im, imgsz=imgsz, conf=conf, iou=iou, max_det=max_det,
                      verbose=False, classes=[0, 1, 2], device=device)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return np.zeros((0, 6), dtype=np.float32)
    b = r.boxes.xyxy.cpu().numpy().astype(np.float32)
    s = r.boxes.conf.cpu().numpy().astype(np.float32)[:, None]
    c = r.boxes.cls.cpu().numpy().astype(np.float32)[:, None]
    return np.concatenate([b, s, c], axis=1)

def nms_merge(boxes, iou_thr=0.6, max_det=300):
    if len(boxes) == 0:
        return boxes
    out = []
    for cls in [0, 1, 2]:
        b = boxes[boxes[:, 5] == cls]
        if len(b) == 0:
            continue
        idx = nms(torch.from_numpy(b[:, :4]), torch.from_numpy(b[:, 4]), iou_thr)
        b = b[idx.numpy()]
        out.append(b)
    if not out:
        return np.zeros((0, 6), dtype=np.float32)
    out = np.concatenate(out, axis=0)
    order = np.argsort(-out[:, 4])[:max_det]
    return out[order]

def infer_image(model, im, args):
    H, W = im.shape[:2]
    all_boxes = []
    views = []
    if args.mode in ("full", "tile_plus_full"):
        all_boxes.append(predict_boxes(model, im, args.full_imgsz, args.conf, args.iou, args.full_max_det))
    if args.mode in ("tile", "tile_plus_full"):
        tiles = make_tiles(W, H, args.tile, args.overlap)
        for (x1, y1, x2, y2) in tiles:
            crop = im[y1:y2, x1:x2]
            b = predict_boxes(model, crop, args.tile_imgsz, args.conf, args.iou, args.max_det)
            if len(b):
                b[:, [0, 2]] += x1
                b[:, [1, 3]] += y1
                all_boxes.append(b)
        views = tiles
    if args.mode == "full_flip":
        b1 = predict_boxes(model, im, args.full_imgsz, args.conf, args.iou, args.full_max_det)
        b2 = predict_boxes(model, im[:, ::-1, :], args.full_imgsz, args.conf, args.iou, args.full_max_det)
        if len(b2):
            x1 = b2[:, 0].copy(); x2 = b2[:, 2].copy()
            b2[:, 0] = W - x2; b2[:, 2] = W - x1
        all_boxes = [b1, b2]
    if args.mode == "tile_plus_full_flip":
        b1 = predict_boxes(model, im, args.full_imgsz, args.conf, args.iou, args.full_max_det)
        b2 = predict_boxes(model, im[:, ::-1, :], args.full_imgsz, args.conf, args.iou, args.full_max_det)
        if len(b2):
            x1 = b2[:, 0].copy(); x2 = b2[:, 2].copy()
            b2[:, 0] = W - x2; b2[:, 2] = W - x1
        all_boxes = [b1, b2]
        tiles = make_tiles(W, H, args.tile, args.overlap)
        for (x1, y1, x2, y2) in tiles:
            crop = im[y1:y2, x1:x2]
            b = predict_boxes(model, crop, args.tile_imgsz, args.conf, args.iou, args.max_det)
            if len(b):
                b[:, [0, 2]] += x1
                b[:, [1, 3]] += y1
                all_boxes.append(b)
        views = tiles
    if not all_boxes:
        return np.zeros((0, 6), dtype=np.float32), views
    boxes = np.concatenate(all_boxes, axis=0)
    boxes[:, 0] = np.clip(boxes[:, 0], 0, W - 1)
    boxes[:, 1] = np.clip(boxes[:, 1], 0, H - 1)
    boxes[:, 2] = np.clip(boxes[:, 2], 1, W)
    boxes[:, 3] = np.clip(boxes[:, 3], 1, H)
    keep = (boxes[:, 2] > boxes[:, 0] + 1) & (boxes[:, 3] > boxes[:, 1] + 1)
    boxes = boxes[keep]
    if args.merge == "nms":
        boxes = nms_merge(boxes, args.merge_iou, args.max_det)
    return boxes, views

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="full", choices=["full", "tile", "tile_plus_full", "full_flip", "tile_plus_full_flip"])
    ap.add_argument("--full-imgsz", type=int, default=640)
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--tile-imgsz", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--merge", default="nms", choices=["nms", "none"])
    ap.add_argument("--merge-iou", type=float, default=0.6)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--full-max-det", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    model = YOLO(args.model)
    files = sorted(f for f in os.listdir(IMG_DIR) if f.endswith(".jpg"))
    if args.limit:
        files = files[:args.limit]
    records = {}
    t0 = time.time()
    n_tiles_total = 0
    for i, f in enumerate(files):
        im = np.array(Image.open(os.path.join(IMG_DIR, f)).convert("RGB"))
        boxes, tiles = infer_image(model, im, args)
        n_tiles_total += len(tiles) + (1 if args.mode != "tile" else 0)
        records[f] = boxes.tolist()
        if (i + 1) % 25 == 0:
            dt = time.time() - t0
            print(f"{i+1}/{len(files)} images, {dt:.1f}s, {dt/(i+1):.2f}s/img", flush=True)
    meta = vars(args)
    meta["seconds"] = time.time() - t0
    meta["views_per_image_mean"] = n_tiles_total / len(files)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "predictions": records}, fh)
    print("saved", args.out, "images", len(records), "time", meta["seconds"])

if __name__ == "__main__":
    main()
