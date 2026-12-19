# -*- coding: utf-8 -*-
"""Convert the full official VisDrone-DET val split to the 3-class YOLO label space.

Classes (project convention): 0 person, 1 car, 2 two-wheeler (bicycle + motorcycle).
The converter writes YOLO labels next to the VisDrone val images. It does not copy images.
"""
import os, json
from collections import Counter
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
RAW = os.path.join(ROOT, "data", "VisDrone2019-DET-val")
IMG_DIR = os.path.join(RAW, "images")
ANN_DIR = os.path.join(RAW, "annotations")
LBL_DIR = os.path.join(RAW, "labels")
CLASS_NAMES = ["person", "car", "two-wheeler"]
KEEP = {1: 0, 4: 1, 3: 2, 10: 2}

def main():
    os.makedirs(LBL_DIR, exist_ok=True)
    cls_count = Counter()
    boxes_per_img = []
    areas = []
    n_imgs = 0
    for name in sorted(os.listdir(ANN_DIR)):
        if not name.endswith(".txt"):
            continue
        stem = name[:-4]
        img_path = os.path.join(IMG_DIR, stem + ".jpg")
        if not os.path.exists(img_path):
            continue
        w, h = Image.open(img_path).size
        rows = []
        with open(os.path.join(ANN_DIR, name), encoding="utf-8", errors="ignore") as f:
            for line in f:
                p = line.strip().split(",")
                if len(p) < 6:
                    continue
                x, y, bw, bh, score, cid = map(int, p[:6])
                if score != 1 or cid not in KEEP or bw <= 0 or bh <= 0:
                    continue
                cls = KEEP[cid]
                cls_count[cls] += 1
                areas.append(bw * bh)
                rows.append((cls, (x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h))
        with open(os.path.join(LBL_DIR, stem + ".txt"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write("%d %.6f %.6f %.6f %.6f\n" % r)
        boxes_per_img.append(len(rows))
        n_imgs += 1
    stats = {
        "images": n_imgs,
        "boxes": int(sum(cls_count.values())),
        "per_class": {CLASS_NAMES[k]: int(v) for k, v in sorted(cls_count.items())},
        "boxes_per_image_mean": float(sum(boxes_per_img) / max(1, len(boxes_per_img))),
        "boxes_per_image_max": int(max(boxes_per_img) if boxes_per_img else 0),
        "area_px": {
            "min": float(min(areas)), "median": float(sorted(areas)[len(areas)//2]), "max": float(max(areas)),
            "small_lt_32x32_frac": float(sum(a < 1024 for a in areas) / len(areas)),
            "medium_32_to_96_frac": float(sum(1024 <= a < 9216 for a in areas) / len(areas)),
            "large_gt_96_frac": float(sum(a >= 9216 for a in areas) / len(areas)),
        },
    }
    out_dir = os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "val_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))

if __name__ == "__main__":
    main()
