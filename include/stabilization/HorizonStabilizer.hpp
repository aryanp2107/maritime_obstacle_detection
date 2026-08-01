#pragma once
#include <opencv2/opencv.hpp>

class HorizonStabilizer{
    public:
    cv::Mat stabilize(
        const cv::Mat& frame,
        double rollDegrees
    );
};