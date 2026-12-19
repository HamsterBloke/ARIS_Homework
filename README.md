# ScaleFuse: Size-Aware Multi-Resolution Fusion for Small-Object Detection in Aerial Imagery

Official code and experiment artifacts for the course paper "ScaleFuse: Size-Aware Multi-Resolution Fusion for Small-Object Detection in Aerial Imagery" (CVPR 2026 format).

## What this repository contains

- **Training-free multi-resolution inference.** A frozen YOLOv8n detector is evaluated at four full-frame scales (640, 960, 1280, 1600) and the predictions are fused with **Scale-Aware Weighted Box Fusion (SA-WBF)**.
- **SA-WBF.** A box from resolution r gets a reliability that depends on its area:
  rho = (r/640)^{gamma * (phi(A) - s0)}, phi(A) = exp(-sqrt(A)/tau).
  Tiny objects favour high resolution; large objects favour low resolution. Confidence also receives a cross-view support factor.
- **Reproducible results.** The trained base weights, evaluation code, per-image prediction protocol, result JSONs, and scripts used for all tables are included.

Headline result on the 548-image VisDrone-DET validation split (three classes: person, car, two-wheeler; base model trained on a 300-image subset):

| Method | AP | AP50 | AP_s | AP_m | AP_l |
|---|---:|---:|---:|---:|---:|
| YOLOv8n @ 640 | 15.55 | 29.71 | 5.26 | 20.83 | 28.90 |
| Best single resolution (1600) | 23.34 | 42.25 | 13.49 | 23.95 | 14.20 |
| Multi-scale NMS | 24.23 | 44.04 | 12.78 | 26.93 | 23.22 |
| Multi-scale WBF | 24.88 | 45.19 | 13.72 | 27.24 | 21.21 |
| **ScaleFuse (ours)** | **25.14** | **45.43** | **13.78** | **27.90** | 24.13 |

## Layout

    ScaleFuse/
      src/
        infer.py                 # multi-view / tiled inference, saves predictions
        fuse.py                  # NMS, WBF and SA-WBF fusion
        evaluate.py              # COCO-style AP evaluator used in the paper
        prepare_visdrone_val.py  # convert VisDrone val annotations to 3-class YOLO labels
        run_video.py             # apply {640,960} ScaleFuse to a video
        train_baseline.py        # fine-tune the 300-image base detector
        prepare_training_data.py # copy selected VisDrone images and write data.yaml
        bench_final.py           # latency measurement
      weights/
        best.pt                  # base detector used for all reported results
      data/
        train300/                # list + labels of the 300 training images
        val60/                   # list + labels of the 60 model-selection images
      results/
        eval/                    # evaluation JSONs for all key variants
        val_stats.json           # dataset statistics
        latency.json             # CPU latency measurements
        video_stats_video1.json
        video_stats_video2.json
      scripts/                   # convenience commands
      docs/                      # ARIS workflow and artifact notes

## Setup

    conda create -n scalefuse python=3.12 -y
    conda activate scalefuse
    pip install -r requirements.txt

The paper's numbers were produced with PyTorch 2.15.0+cpu and Ultralytics 8.4.216 on a 20-thread CPU. A GPU is optional. The COCO-initialized yolov8n.pt used to start fine-tuning is downloaded automatically by Ultralytics when training.

## Data

The evaluation uses the official VisDrone2019-DET validation split.

1. Download the validation archive (about 1.5 GB), for example from
   https://ultralytics.com/assets/VisDrone2019-DET-val.zip.
2. Extract it so that the paths are:

       data/VisDrone2019-DET-val/images/*.jpg
       data/VisDrone2019-DET-val/annotations/*.txt

3. Convert the official annotations to the paper's three-class YOLO labels:

       python src/prepare_visdrone_val.py

This writes labels next to the images and creates results/val_stats.json. If the script is run from another directory, its output may be written next to the script; inspect the printed path.

To retrain the base detector, also download
https://ultralytics.com/assets/VisDrone2019-DET-train.zip and extract it to
data/VisDrone2019-DET-train/. Then:

    python src/prepare_training_data.py
    python src/train_baseline.py

The exact 300 training and 60 model-selection file lists are preserved under
data/train300/files.txt and data/val60/files.txt, so the retrained model matches
the paper's low-data setting. The included weights/best.pt is the detector used for
the reported experiments.

## Reproducing the main result

Run each command from the repository root. The four-scale pipeline uses the four saved
prediction files, then SA-WBF, then the evaluator:

    python src/infer.py --mode full --full-imgsz 640  --out preds/full640.json
    python src/infer.py --mode full --full-imgsz 960  --out preds/full960.json
    python src/infer.py --mode full --full-imgsz 1280 --out preds/full1280.json
    python src/infer.py --mode full --full-imgsz 1600 --out preds/full1600.json

    python src/fuse.py --inputs preds/full640.json preds/full960.json preds/full1280.json preds/full1600.json --sawbf --gamma 2 --s0 0.3 --support-bonus 0.1 --iou 0.55 --out preds/sawbf.json

    python src/evaluate.py --pred preds/sawbf.json --out results/sawbf_eval.json

The remaining rows of Table 1 are obtained by changing the --mode / --full-imgsz
options or using --method nms / --method wbf in fuse.py. See
scripts/reproduce_main.ps1 for a complete Windows command list.

For a video:

    python src/run_video.py --video video1.mp4 --out outputs/scale_fuse_video1.mp4

Place input clips in origin_video/. The included results use two views, {640,960},
and a confidence threshold of 0.25 for display.

## Result mapping

- results/eval/full640.json ... full1600.json: single-scale rows of Table 1.
- results/eval/tile640.json: eight-tile slicing baseline.
- results/eval/nms4_full.json, wbf4_full.json, sawbf_full.json: fusion rows.
- results/eval/*_100.json: 100-image development-subset ablations in Table 2.
- results/latency.json: per-scale and four-view CPU latency.
- results/video_stats_video1.json, results/video_stats_video2.json: per-frame detection counts.
- The paper's figures are part of the manuscript PDF; this code archive focuses on code, weights, and numerical results.

## How the method is implemented

For a cluster C:

- phi(A) = exp(-sqrt(A)/tau) and rho = (r/640)^{gamma * (phi(A) - s0)}.
- omega_i = s_i * rho_i.
- The fused box is the omega-weighted mean; the fused score is the omega-weighted mean
  of scores times min(n_C,3)/3 times the support factor (1 + lambda * nu_C / |V|).
- Defaults: tau=24, gamma=2, s0=0.3, lambda=0.1, IoU grouping threshold 0.55.

No detector weights are updated by the fusion stage.

## Notes

- The base detector is intentionally compact (300 training images), so absolute AP is
  much lower than state-of-the-art VisDrone detectors. The controlled comparison isolates
  the effect of inference resolution and fusion.
- The video clips have no ground-truth annotations; the video table is a deployment
  study, not an accuracy benchmark.
- The code was developed with the ARIS research workflow. See docs/ARIS_WORKFLOW.md.
