// Object tracking, no filter vs kalman

// To run script: Needs cmake + opencv
// cmake -S . -B build
// cmake --build build --target track
// ./build/track videos/FILENAME.mp4

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include "SimpleTracker.hpp"
#include "KalmanTracker.hpp"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "Usage: ./track <video file>\n";
        return -1;
    }

    // load model
    cv::dnn::Net net = cv::dnn::readNetFromONNX("baseline_yolov8n/weights/best.onnx");

    cv::VideoCapture cap(argv[1]);
    if (!cap.isOpened()) {
        std::cout << "Could not open video.\n";
        return -1;
    }
    SimpleTracker simpleTracker;
    MultiTracker kalmanTracker;
    cv::Mat frame;

    while (cap.read(frame)) {
        // make 640x640 image for model
        cv::Mat blob = cv::dnn::blobFromImage(frame, 1.0 / 255.0, cv::Size(640, 640), cv::Scalar(), true, false);
        net.setInput(blob);
        cv::Mat out = net.forward();

        // output: 1, 4+classes, 8400, flip: 8400, 4+classes
        cv::Mat dets(out.size[1], out.size[2], CV_32F, out.ptr<float>());
        cv::transpose(dets, dets);

        // scale boxes back to real frame size
        float sx = frame.cols/640.0;
        float sy = frame.rows/640.0;

        std::vector<cv::Rect> boxes;
        std::vector<float> scores;
        for (int i = 0; i < dets.rows; i++) {
            float* row = dets.ptr<float>(i);

            // find best class score for box
            float conf = 0;
            for (int c = 4; c < dets.cols; c++) {
                if (row[c] > conf) {
                    conf = row[c];
                }
            }
            if (conf < 0.4) {
                continue;
            }

            // box (center x, center y, w, h)
            float cx = row[0] * sx;
            float cy = row[1] * sy;
            float w = row[2] * sx;
            float h = row[3] * sy;
            boxes.push_back(cv::Rect(cx - w / 2, cy - h / 2, w, h));
            scores.push_back(conf);
        }

        // remove overlapping duplicate boxes
        std::vector<int> keep;
        cv::dnn::NMSBoxes(boxes, scores, 0.4, 0.5, keep);
        std::vector<cv::Rect> detections;
        for (int i = 0; i < keep.size(); i++) {
            detections.push_back(boxes[keep[i]]);
        }

        // feed detections to both trackers
        std::vector<RawTrack> simpleResult = simpleTracker.update(detections);
        std::vector<TrackedBox> kalmanResult = kalmanTracker.update(detections);

        // draw no filter tracker mat
        cv::Mat left = frame.clone();
        for (int i = 0; i < simpleResult.size(); i++) {
            cv::Rect box = simpleResult[i].box;
            cv::rectangle(left, box, cv::Scalar(0, 255, 0), 2);
            cv::putText(left, "id " + std::to_string(simpleResult[i].id), cv::Point(box.x, box.y - 5),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
        }
        cv::putText(left, "No filter", cv::Point(20, 40), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 0), 2);

        // draw kalman tracker mat
        cv::Mat right = frame.clone();
        for (int i = 0; i < kalmanResult.size(); i++) {
            cv::Rect box = kalmanResult[i].box;
            cv::rectangle(right, box, cv::Scalar(0, 255, 0), 2);
            cv::putText(right, "id " + std::to_string(kalmanResult[i].id), cv::Point(box.x, box.y - 5),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
        }
        cv::putText(right, "Kalman", cv::Point(20, 40), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 0), 2);

        // concatenate frames
        cv::Mat both;
        cv::hconcat(left, right, both); 
        cv::resize(both, both, cv::Size(both.cols / 2, both.rows / 2));

        cv::imshow("No filter vs Kalman", both);
        if (cv::waitKey(1) == 27) {
            break;
        }
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}
