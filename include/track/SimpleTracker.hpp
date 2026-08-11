#pragma once
#include <opencv2/opencv.hpp>
#include <vector>

// box with id number
struct RawTrack {
    int id;
    cv::Rect box;
};

// follow objects using overlap
class SimpleTracker {
public:
    std::vector<RawTrack> update(std::vector<cv::Rect> detections);

private:
    // object to follow 
    struct Item {
        int id;
        cv::Rect box;
        int missed;
    };
    std::vector<Item> tracks;
    int nextId = 0;
};
