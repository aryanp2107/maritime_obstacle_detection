"""
Shared configuration for the maritime obstacle-detection pipeline.

All scripts import from here so paths and experiment parameters live in ONE place.
Override any value with an environment variable of the same name (upper-case),
or edit the defaults below.

The defaults assume the Google Colab layout used during development:
  - dataset staged on local NVMe at /content/unified_maritime
  - trained weights on Drive at /content/drive/MyDrive/maritime_runs/...
Change DATASET_ROOT / WEIGHTS_DIR for a local or server run.
"""

import os

def _env(key, default):
    return os.environ.get(key, default)

# ---- paths ----
DATASET_ROOT = _env("DATASET_ROOT", "/content/unified_maritime")
IMG_DIR      = f"{DATASET_ROOT}/images"
LBL_DIR      = f"{DATASET_ROOT}/labels"
VAL_IMG_DIR  = f"{IMG_DIR}/val"
VAL_LBL_DIR  = f"{LBL_DIR}/val"

WEIGHTS_DIR  = _env("WEIGHTS_DIR", "/content/drive/MyDrive/maritime_runs/baseline_yolov8n/weights")
WEIGHTS_PT   = f"{WEIGHTS_DIR}/best.pt"
WEIGHTS_ONNX = f"{WEIGHTS_DIR}/best.onnx"

RUNS_PROJECT = _env("RUNS_PROJECT", "/content/drive/MyDrive/maritime_runs")
OUT_DIR      = _env("OUT_DIR", "/content/outputs")   # figures, videos, plots

# ---- detector / training ----
IMGSZ   = 640
CONF    = 0.25
GT_IOU  = 0.50
DEVICE  = _env("DEVICE", "cpu")   # onnxruntime CUDA provider is broken in the Colab image

# ---- synthetic perturbation (RQ1) ----
FPS            = 5.0        # effective frame rate (USVTrack stride-5 from 25 fps)
HFOV_DEG       = 80.0       # assumed FOV (USVTrack ships no calibration)
ROLL_AMP_DEG   = 30.0       # stress-test amplitude for the ablation; demo uses less
ROLL_FREQ_HZ   = 0.25
PITCH_AMP_DEG  = 15.0
PITCH_FREQ_HZ  = 0.15
# simulated-IMU error fed to the corrector (never the true angle)
EST_BIAS_DEG   = 0.5
EST_NOISE_DEG  = 1.0
EST_LATENCY_FR = 1

# ---- tracker (RQ2) ----
ASSOC_IOU    = 0.30
MAX_AGE      = 1
MIN_HITS     = 2
SUPPRESS_IOU = 0.70

SEED = 0
