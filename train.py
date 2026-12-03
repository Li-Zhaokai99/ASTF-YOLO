"""Train one ASTF-YOLO model.  Examples:
    python train.py --cfg configs/full_astfyolo.yaml --data data/tt100k.yaml --name astf_yolo_s0 --seed 0
    python train.py --cfg yolo11s.yaml                      --data data/tt100k.yaml --name yolo11s_s0   --seed 0   # Exp.1 baseline
All models are trained from scratch (pretrained=False) with identical hyper-parameters."""
import argparse, os
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
from ultralytics import YOLO

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--patience", type=int, default=70)
    a = ap.parse_args()
    model = YOLO(a.cfg)  # build from yaml (scale 's' is selected by the file name in stock configs; ours default to 's' below)
    model.train(data=a.data, epochs=a.epochs, imgsz=640, batch=a.batch, workers=a.workers, device=a.device,
                optimizer="SGD", lr0=0.01, momentum=0.937, weight_decay=5e-4, box=7.5, cls=0.5, dfl=1.5,
                pretrained=False, seed=a.seed, deterministic=True, patience=a.patience,
                project="runs/train", name=a.name, exist_ok=True, amp=True)
