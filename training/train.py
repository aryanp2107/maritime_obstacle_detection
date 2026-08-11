"""
02 - Train the single-class (Class-0 obstacle) YOLOv8n detector.

Writes the training yaml, then runs Ultralytics training. Checkpoints go to
RUNS_PROJECT (point it at Drive so a Colab disconnect doesn't lose the run).
Reproduces the notebook's baseline: yolov8n, 100 epochs, patience 20, imgsz 640.

Usage:
    python scripts/02_train.py
    python scripts/02_train.py --epochs 100 --batch 32
"""
import argparse, sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from configs import config as C


def write_yaml(path):
    lines = [f"path: {C.DATASET_ROOT}", "train: images/train", "val: images/val",
             "nc: 1", "names:", "  0: obstacle"]
    Path(path).write_text("\n".join(lines) + "\n")
    print(f"wrote {path}:\n" + Path(path).read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--name", default="baseline_yolov8n")
    a = ap.parse_args()

    from ultralytics import YOLO
    yaml_path = f"{C.DATASET_ROOT}/data.yaml"
    write_yaml(yaml_path)

    model = YOLO(a.model)
    model.train(data=yaml_path, epochs=a.epochs, patience=a.patience,
                imgsz=C.IMGSZ, batch=a.batch, project=C.RUNS_PROJECT, name=a.name)
    print(f"\nDone. Weights in {C.RUNS_PROJECT}/{a.name}/weights/")


if __name__ == "__main__":
    main()
