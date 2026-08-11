#pragma once
#include <opencv2/opencv.hpp>
#include <vector>

// box with id number
struct TrackedBox {
    int id;
    cv::Rect box;
};

// object to follow
struct Track {
    int id;
    cv::KalmanFilter kf;
    cv::Rect box;
    int missed;
};

// multiple tracker using a kalman filter
class MultiTracker {
public:
    std::vector<TrackedBox> update(std::vector<cv::Rect> detections);

private:
    std::vector<Track> tracks;
    int nextId = 0;

    // new kfilter 
    cv::KalmanFilter makeFilter(cv::Rect box);
};
