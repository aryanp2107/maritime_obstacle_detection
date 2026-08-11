"""
03 - Per-dataset validation (USVTrack vs LaRS).

The blended val number is USVTrack-heavy and hides the LaRS signal, so this
carves the val split into per-source subsets (by filename prefix: usv_s* vs the
rest) via symlinks, writes a val-only yaml for each, and runs `yolo val` on both.
Reproduces the notebook's split that gave USVTrack mAP50 0.918 / LaRS 0.482.

Usage:
    python scripts/03_validate_per_dataset.py
    python scripts/03_validate_per_dataset.py --weights /path/to/best.pt
"""
import argparse, glob, os, sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from configs import config as C


def build_subsets():
    for src in ("usv", "lars"):
        for sub in ("images", "labels"):
            os.makedirs(f"{C.DATASET_ROOT}/{sub}/val_{src}", exist_ok=True)
    for img in glob.glob(f"{C.VAL_IMG_DIR}/*.jpg"):
        stem = Path(img).stem
        src = "usv" if stem.startswith("usv_s") else "lars"
        lbl = f"{C.VAL_LBL_DIR}/{stem}.txt"
        di = f"{C.DATASET_ROOT}/images/val_{src}/{stem}.jpg"
        dl = f"{C.DATASET_ROOT}/labels/val_{src}/{stem}.txt"
        if not os.path.exists(di): os.symlink(img, di)
        if os.path.exists(lbl) and not os.path.exists(dl): os.symlink(lbl, dl)
    for src in ("usv", "lars"):
        n = len(glob.glob(f"{C.DATASET_ROOT}/images/val_{src}/*.jpg"))
        print(f"  val_{src}: {n} images")


def write_val_yaml(src):
    p = f"{C.DATASET_ROOT}/val_{src}.yaml"
    Path(p).write_text("\n".join([f"path: {C.DATASET_ROOT}", "train: images/train",
                                  f"val: images/val_{src}", "nc: 1", "names:",
                                  "  0: obstacle"]) + "\n")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=C.WEIGHTS_PT)
    a = ap.parse_args()
    from ultralytics import YOLO

    print("building per-source val subsets:")
    build_subsets()
    model = YOLO(a.weights, task="detect")
    for src in ("usv", "lars"):
        y = write_val_yaml(src)
        print(f"\n=== validating {src.upper()} ===")
        model.val(data=y, imgsz=C.IMGSZ, device=C.DEVICE, name=f"val_{src}")


if __name__ == "__main__":
    main()
