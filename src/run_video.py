import os, sys, json, time, argparse
import cv2
import numpy as np
from ultralytics import YOLO
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer import predict_boxes
from fuse import sawbf_fuse

BASE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(BASE)
MODEL = os.path.join(ROOT, "weights", "best.pt")
COL = {0: (101, 166, 0), 1: (178, 114, 0), 2: (0, 159, 230)}  # BGR
NAMES = {0: "person", 1: "car", 2: "two-wheeler"}

def draw(frame, boxes, conf=0.25):
    n = 0
    for x1, y1, x2, y2, s, c in boxes:
        if s < conf: continue
        c = int(c)
        col = COL.get(c, (255, 0, 255))
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 1, cv2.LINE_AA)
        label = f"{NAMES[c]} {s:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.32, 1)
        cv2.rectangle(frame, (int(x1), max(0, int(y1)-th-2)), (int(x1)+tw+2, int(y1)), col, -1)
        cv2.putText(frame, label, (int(x1)+1, max(6, int(y1)-2)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255,255,255), 1, cv2.LINE_AA)
        n += 1
    return n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--views", default="640,960")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--save-frames", default="")
    args = ap.parse_args()
    views = [int(v) for v in args.views.split(",")]
    model = YOLO(MODEL)
    cap = cv2.VideoCapture(os.path.join(ROOT, "origin_video", args.video))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out_path = os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    counts = []; t0 = time.time(); i = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        arrs = []; base = None
        for r in views:
            p = predict_boxes(model, rgb, r, 0.001, 0.7, 300)
            if r == 640: base = p.copy()
            arrs.append(np.concatenate([p, np.full((len(p),1), r, np.float32)], axis=1))
        arr = np.concatenate(arrs)
        fused = sawbf_fuse(arr, 0.55, gamma=2.0, tau=24.0, base_res=640.0, support_bonus=0.1, n_views=len(views), s0=0.3)
        nb = int((base[:,4] >= args.conf).sum()) if base is not None else 0
        nf = int((fused[:,4] >= args.conf).sum()) if len(fused) else 0
        draw(frame, fused, args.conf)
        writer.write(frame)
        counts.append({"frame": i, "base": nb, "fused": nf})
        i += 1
        if i % 25 == 0:
            dt = time.time()-t0
            print(f"{i}/{nframes} frames, {dt:.1f}s, {dt/i:.2f}s/frame", flush=True)
        if i % 60 == 0:
            cv2.imwrite(os.path.join(BASE, f"video_frame_{args.video[:-4]}_{i:04d}.jpg"), frame)
    cap.release(); writer.release()
    meta = {"video": args.video, "frames": i, "fps": fps, "views": views, "seconds": time.time()-t0,
            "mean_base": float(np.mean([c["base"] for c in counts])), "mean_fused": float(np.mean([c["fused"] for c in counts])),
            "mean_gain": float(np.mean([c["fused"]-c["base"] for c in counts]))}
    json.dump({"meta": meta, "counts": counts}, open(os.path.join(BASE, f"video_stats_{args.video[:-4]}.json"), "w"), indent=2)
    print(json.dumps(meta, indent=2))

if __name__ == "__main__":
    main()
