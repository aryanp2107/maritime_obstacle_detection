# Test custom model at 3 confidence thresholds
# lower threshold = more cautious (catches faint buoys, but more false boxes)
# To run script:  python confidence_threshold.py videos/FILENAME.mp4


# ----------------------

import sys
import cv2
from ultralytics import YOLO

if len(sys.argv) < 2:
    print("Usage: python confidence_threshold.py <video file>")
    sys.exit(1)
video = sys.argv[1]

model = YOLO("baseline_yolov8n/weights/best.onnx")
thresholds = [0.15, 0.25, 0.35]

cap = cv2.VideoCapture(video)
frame_i = 0
totals = {t: 0 for t in thresholds}
while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break

    # run the same model at each threshold
    panels = []
    for t in thresholds:
        res = model(frame, conf=t, verbose=False)[0]
        totals[t] += len(res.boxes)
        panel = res.plot()
        cv2.putText(panel, f"conf {t}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        panels.append(panel)
    frame_i += 1

    both = cv2.hconcat(panels)
    both = cv2.resize(both, (both.shape[1] // 3, both.shape[0] // 3))
    cv2.imshow("confidence threshold testing", both)
    if cv2.waitKey(1) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# print total detection and average object per frame
print("\ntotal objects detected:")
for t in thresholds:
    print(f"    threshold: {t} ------- total: {totals[t]}")
if frame_i:
    print("avg objects per frame:")
    for t in thresholds:
        print(f"    threshold {t} ------- avg: {totals[t] / frame_i:.2f}")
