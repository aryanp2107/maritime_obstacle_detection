# Testing yolov8 vs custom model
# To run script:  python3 compare_models.py videos/FILENAME.mp4

# ----------------------

import sys
import cv2
from ultralytics import YOLO

if len(sys.argv) < 2:
    print("Usage: python3 compare_models.py <video file>")
    sys.exit(1)
video = sys.argv[1]

original  = YOLO("yolov8n.pt")  # stock yolov8
custom = YOLO("baseline_yolov8n/weights/best.onnx")  # custom class-agnostic model

cap = cv2.VideoCapture(video)
frame_i = 0
original_total_object_count = 0
custom_total_object_count = 0

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break

    # run models on same frame (confidence threshold: 0.4)
    original_res  = original(frame, conf=0.15,verbose=False)[0]
    custom_res = custom(frame, conf=0.15, verbose=False)[0]

    # count detections for frames
    n_original  = len(original_res.boxes)
    n_custom = len(custom_res.boxes)
    original_total_object_count  += n_original
    custom_total_object_count += n_custom
    frame_i += 1

    left  = original_res.plot()
    right = custom_res.plot()

    cv2.putText(left,  "Original YOLOv8n", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(right, "Custom",        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    both = cv2.hconcat([left, right])
    both = cv2.resize(both, (both.shape[1] // 2, both.shape[0] // 2))
    cv2.imshow("original vs custom", both)
    if cv2.waitKey(1) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# total object detection over each video
print(f"\ntotal detections   original {original_total_object_count}   custom {custom_total_object_count}")
if frame_i:
    print(f"avg per frame      original {original_total_object_count / frame_i:.2f}   custom {custom_total_object_count / frame_i:.2f}")
