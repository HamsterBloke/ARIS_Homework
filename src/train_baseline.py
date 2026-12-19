# -*- coding: utf-8 -*-
"""Reproduce the 300-image VisDrone fine-tuning run used as the base detector.

The exact 300 training and 60 model-selection image lists are stored under data/.
Run scripts/prepare_training_data.py first to copy the corresponding images from the
official VisDrone training split and generate an absolute-path data.yaml.
"""
import os
from ultralytics import YOLO

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)

def main():
    data_yaml = os.path.join(ROOT, "data", "train300", "data.yaml")
    # Ultralytics downloads the COCO-initialized YOLOv8n checkpoint if it is not cached.
    model = YOLO("yolov8n.pt")
    model.train(
        data=data_yaml,
        epochs=30,
        imgsz=640,
        batch=8,
        device="cpu",
        patience=15,
        lr0=0.01,
        workers=0,
        seed=0,
        deterministic=True,
        project=os.path.join(ROOT, "runs"),
        name="base_yolov8n",
        exist_ok=True,
    )

if __name__ == "__main__":
    main()
