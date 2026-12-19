# -*- coding: utf-8 -*-
"""Copy the selected VisDrone training images and build an absolute-path data.yaml.

The label files for the selected images are already provided under data/train300/labels
and data/val60/labels. This script only copies the image files from the downloaded
VisDrone-DET-train split and writes a YAML file that Ultralytics can read.
"""
import os, shutil

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
RAW = os.path.join(ROOT, "data", "VisDrone2019-DET-train", "images")
OUT = os.path.join(ROOT, "data")

def copy_list(list_path, split):
    dst = os.path.join(OUT, split, "images")
    os.makedirs(dst, exist_ok=True)
    n = 0
    with open(list_path) as f:
        for name in f:
            name = name.strip()
            if not name:
                continue
            src = os.path.join(RAW, name)
            if not os.path.exists(src):
                raise FileNotFoundError(src)
            shutil.copyfile(src, os.path.join(dst, name))
            n += 1
    print(split, n)

def main():
    copy_list(os.path.join(OUT, "train300", "files.txt"), "train300")
    copy_list(os.path.join(OUT, "val60", "files.txt"), "val60")
    yaml = (
        f"path: {OUT.replace(os.sep, '/')}\n"
        "train: train300/images\n"
        "val: val60/images\n"
        "nc: 3\n"
        "names: ['person', 'car', 'two-wheeler']\n"
    )
    with open(os.path.join(OUT, "train300", "data.yaml"), "w", encoding="utf-8") as f:
        f.write(yaml)
    print("wrote", os.path.join(OUT, "train300", "data.yaml"))

if __name__ == "__main__":
    main()
