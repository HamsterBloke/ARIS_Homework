$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path preds, results | Out-Null

python src/infer.py --mode full --full-imgsz 640  --out preds/full640.json
python src/infer.py --mode full --full-imgsz 960  --out preds/full960.json
python src/infer.py --mode full --full-imgsz 1280 --out preds/full1280.json
python src/infer.py --mode full --full-imgsz 1600 --out preds/full1600.json

python src/fuse.py --inputs preds/full640.json preds/full960.json preds/full1280.json preds/full1600.json --sawbf --gamma 2 --s0 0.3 --support-bonus 0.1 --iou 0.55 --out preds/sawbf.json
python src/evaluate.py --pred preds/sawbf.json --out results/sawbf_eval.json

foreach ($r in 640,960,1280,1600) {
  python src/evaluate.py --pred preds/full$r.json --out ("results/full" + $r + "_eval.json")
}

python src/fuse.py --inputs preds/full640.json preds/full960.json preds/full1280.json preds/full1600.json --method nms --iou 0.55 --out preds/nms4.json
python src/fuse.py --inputs preds/full640.json preds/full960.json preds/full1280.json preds/full1600.json --method wbf --iou 0.55 --out preds/wbf4.json
python src/evaluate.py --pred preds/nms4.json --out results/nms4_eval.json
python src/evaluate.py --pred preds/wbf4.json --out results/wbf4_eval.json
