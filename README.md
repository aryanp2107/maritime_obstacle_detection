# Marine Obstacle Detection & Horizon Stabilization

A perception pipeline for Autonomous Surface Vessels (ASVs) that couples
**class-agnostic obstacle detection** with **motion compensation** and
**temporal filtering**, to counter the camera pitch/roll induced by wave motion.
Course project for CS5330 (Pattern Recognition & Computer Vision), Northeastern
University.

**Team:** Ananda Sangli, Aryan Alpeshkumar Patel, Julee (Woo Jin) Chung


![Tracking on a hazy urban river](assets/image1.png)

![Tracking on a clear canal](assets/image2.png)



## Repository structure

```
config/            shared configuration (paths, camera intrinsics)
data_prep/         dataset construction: collapse labels, carve val, validate
training/          YOLOv8n training, ONNX export, per-dataset evaluation
experiments/       RQ1/RQ2 experiments and demo scripts (Python)
src/, include/     online C++ pipeline: stabilization, imu, track, detector
CMakeLists.txt     build configuration for the C++ stage
assets/            images used in this README
```

---

## Datasets

Built from **USVTrack** (sequential frames with tracking ground truth; the
temporal domain for RQ1/RQ2) and **LaRS** (diverse panoptic maritime data;
broadens the detector), combined into one `unified_maritime/` corpus.

All annotations collapse to a single `Class 0: obstacle`; obstacle-free frames
are empty label files. LaRS's shoreline-spanning *static obstacle* class is
dropped, so the scope is **dynamic** obstacle detection. Validation holds out
five whole USVTrack sequences to avoid temporal leakage; results are reported
per-dataset because the validation split is USVTrack-heavy.

---

## Setup

```bash
# Python (offline stage) -- Python 3.12 / 3.13
pip install -r data_prep/requirements.txt

# C++ (online stage) -- requires OpenCV 4
mkdir build && cd build && cmake .. && make
```

Paths default to the development layout; override with environment variables
(e.g. DATASET_ROOT, WEIGHTS_DIR) - see config/config.py.

---

## Reproduce

```bash
# 1. build the dataset
python data_prep/collapse_usv_labels.py
python data_prep/collapse_lars_labels.py
python data_prep/carve_usv_val.py
python data_prep/validate_labels.py

# 2. train + export + evaluate
python training/train.py
python training/export_onnx.py
python training/validate_per_dataset.py

# 3. experiments
python experiments/rq1_stabilization.py
python experiments/amplitude_sweep.py
python experiments/ablation.py
python experiments/rq2_tracking.py
```

---

## Results (reported)

| Detector (per dataset) | mAP@50 | Recall |
|---|---|---|
| USVTrack (within-domain) | 0.918 | 0.849 |
| LaRS (generalization)    | 0.482 | 0.453 |

- **RQ1:** under roll +/-30 deg / pitch +/-15 deg, motion reduces recall by
  0.330; stabilization recovers **+0.162** (about half), consistently across
  sequences.
- **RQ2:** the Kalman filter reduces centroid-acceleration jitter by **32-43%**
  and lowers identity fragmentation. Its contribution is temporal smoothing and
  identity preservation, **not** detection recovery.

---

## Method notes

- **Synthetic perturbation (RQ1):** each frame is rotated by a known,
  time-correlated pitch/roll signal via a homography H = K R K^-1; correction
  is driven by a *simulated noisy IMU* (true angle + bias + noise + latency),
  never the ground-truth angle - an anti-circular test.
- **Frozen detector:** trained once and frozen; RQ1/RQ2 are inference-time
  toggles, so measured differences are attributable to the module under test.

## Limitations

The IMU is simulated; the static-obstacle category is excluded (dynamic-obstacle
scope); the homography models rotation only (pitch magnitude depends on an
assumed field of view). The C++ online stage is the Phase-2 target; reported
results were produced by the Python offline stage.

## Acknowledgment

Course project for CS5330, Prof. Bruce Maxwell, Northeastern University.
