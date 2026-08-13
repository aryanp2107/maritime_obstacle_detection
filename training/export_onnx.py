"""
04 - Export best.pt to ONNX and verify the export is faithful.

Exports at opset 12 (safe for OpenCV DNN / ONNX Runtime C++, and ingestible by
TensorRT for Phase 2), then re-validates the .onnx on the USVTrack val subset to
confirm the numbers match the .pt (within noise). Output tensor is (1, 5, 8400):
4 box coords + 1 obstacle score per candidate -- the payoff of the Class-0 collapse.

Run 03 first (it builds the val_usv subset this uses for the faithfulness check).

Usage:
    python scripts/04_export_onnx.py
"""
import argparse, sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from configs import config as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=C.WEIGHTS_PT)
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()
    from ultralytics import YOLO

    print(f"exporting {a.weights} -> ONNX (opset 12, imgsz {C.IMGSZ})")
    YOLO(a.weights, task="detect").export(format="onnx", opset=12, imgsz=C.IMGSZ, simplify=True)
    onnx_path = str(Path(a.weights).with_suffix(".onnx"))
    print(f"exported: {onnx_path}")

    if not a.no_verify:
        val_yaml = f"{C.DATASET_ROOT}/val_usv.yaml"
        if Path(val_yaml).exists():
            print("\nverifying ONNX matches .pt on USVTrack val (expect ~0.918 mAP50):")
            YOLO(onnx_path, task="detect").val(data=val_yaml, imgsz=C.IMGSZ, device="cpu")
        else:
            print(f"skip verify: {val_yaml} not found (run 03_validate_per_dataset.py first)")


if __name__ == "__main__":
    main()
