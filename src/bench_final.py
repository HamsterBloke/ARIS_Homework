import os, time, json, sys
import numpy as np
from PIL import Image
from ultralytics import YOLO
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fuse import sawbf_fuse, wbf_fuse
from infer import predict_boxes

BASE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(BASE)
MODEL = os.path.join(ROOT, "weights", "best.pt")
IMG = os.path.join(ROOT, "data/VisDrone2019-DET-val/images")
model = YOLO(MODEL)
files = sorted(f for f in os.listdir(IMG) if f.endswith(".jpg"))[:30]

def run_one(im, res):
    return predict_boxes(model, im, res, 0.001, 0.7, 300)[:, :6]

# warmup
for f in files[:2]:
    im = np.array(Image.open(os.path.join(IMG, f)).convert("RGB"))
    for r in [640, 960, 1280, 1600]: run_one(im, r)

results = {}
for r in [640, 960, 1280, 1600]:
    t0 = time.time(); n = 0
    for f in files:
        im = np.array(Image.open(os.path.join(IMG, f)).convert("RGB"))
        run_one(im, r); n += 1
    dt = time.time() - t0
    results[f"infer_{r}"] = {"seconds": dt, "ms_per_image": dt / n * 1000, "images": n}
    print("infer", r, dt / n * 1000, "ms/img", flush=True)

# 4-view pipeline including fusion (SA-WBF)
t0 = time.time(); fuse_time = 0; count = 0
for f in files:
    im = np.array(Image.open(os.path.join(IMG, f)).convert("RGB"))
    arrs = []
    for r in [640, 960, 1280, 1600]:
        p = run_one(im, r)
        p = np.concatenate([p, np.full((len(p), 1), r, np.float32)], axis=1)
        arrs.append(p)
    arr = np.concatenate(arrs)
    tf = time.time()
    kept = sawbf_fuse(arr, 0.55, gamma=2.0, tau=24.0, base_res=640.0, support_bonus=0.1, n_views=4, s0=0.3)
    fuse_time += time.time() - tf
    count += 1
dt = time.time() - t0
results["scale_fuse_4view"] = {"seconds": dt, "ms_per_image": dt / count * 1000, "fusion_ms_per_image": fuse_time / count * 1000, "images": count}
print("4-view total", dt / count * 1000, "ms/img, fusion", fuse_time / count * 1000, flush=True)

# time just fusion from precomputed cached arrays
cache = []
for f in files:
    im = np.array(Image.open(os.path.join(IMG, f)).convert("RGB"))
    arrs = []
    for r in [640, 960, 1280, 1600]:
        p = run_one(im, r)
        arrs.append(np.concatenate([p, np.full((len(p), 1), r, np.float32)], axis=1))
    cache.append(np.concatenate(arrs))
for name, fn in [("sawbf_fuse_only", lambda a: sawbf_fuse(a, 0.55, gamma=2.0, tau=24.0, base_res=640.0, support_bonus=0.1, n_views=4, s0=0.3)),
                 ("wbf_fuse_only", lambda a: wbf_fuse(a[:, :6], 0.55))]:
    t0 = time.time()
    for a in cache: fn(a)
    dt = time.time() - t0
    results[name] = {"ms_per_image": dt / len(cache) * 1000, "images": len(cache)}
    print(name, dt / len(cache) * 1000, "ms/img", flush=True)

json.dump(results, open(os.path.join(BASE, "latency.json"), "w"), indent=2)
print(json.dumps(results, indent=2))
