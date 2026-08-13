# Class-Agnostic Maritime Obstacle Detection & Horizon Stabilization

A real-time maritime perception pipeline for Autonomous Surface Vessels (ASVs) that combines deep learning object detection with real-time IMU-driven horizon stabilization. This project is optimized for production performance using C++ and a unified single-class hazard detection strategy.

---

## Core Architecture

* **Class-Agnostic Hazard Detection:** YOLOv8 model trained on a blended footprint of **USVTrack** and **LaRS** datasets, with all target semantics collapsed into a single category (`Class 0: Obstacle`). This architecture eliminates class imbalance and prioritizes any object breaking the water surface.
* **IMU Horizon Stabilization:** Real-time geometric frame-warping via OpenCV homography matrices using synchronized high-frequency pitch and roll telemetry to neutralize camera ego-motion from wave dynamics.
* **State Estimation & Tracking:** A linear Kalman Filter implemented natively in C++ to smooth high-frequency IMU sensor noise and predict bounding box trajectories, eliminating frame-to-frame tracking jitter.

---

## Tech Stack & Dependencies

* **Core Pipeline:** C++ (Modern CMake build pipeline)
* **Computer Vision & Inference:** OpenCV (Core processing & image warping), ONNX Runtime / NVIDIA TensorRT
* **Model Ingestion & Training:** Python 3 (Ultralytics YOLOv8, OpenCV-Python)

---

## Project Structure

```text
marine-obstacle-stabilization/
├── data_prep/         # Python tools for data ingestion & single-class label flattening
├── training/          # YOLOv8 Training workspace and ONNX export utilities
├── include/           # Modular C++ Header files (IMU, Kalman Tracker, YOLO Engine)
├── src/               # Low-latency C++ source implementations & multi-threaded main loop
└── config/            # Camera intrinsic matrices and runtime calibration profiles

---

## Build Commands
camera simulator (introducing fake angle to stable video): 
```bash
./simulate_camera.exe
```

imu stabilizer (for fake imu):
```bash
./imu_stabilizer.exe
```