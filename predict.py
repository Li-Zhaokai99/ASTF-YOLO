"""Run a trained model on an image / folder / video.   python predict.py path/to/best.pt path/to/images --conf 0.25
Requires the patched ultralytics (python patch_ultralytics.py) so that the ASTF modules can be loaded."""
import argparse
from ultralytics import YOLO

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("weights"); ap.add_argument("source")
    ap.add_argument("--conf", type=float, default=0.25); ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    YOLO(a.weights).predict(a.source, conf=a.conf, imgsz=a.imgsz, device=a.device, save=True, project="runs/predict", name="predict")
