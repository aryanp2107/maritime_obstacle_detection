// Ananda Sangli, 08/01/2026, header file for HorizonStabilizer class
// stabilizes the input video by applying a known roll(t)
#pragma once
#include <opencv2/opencv.hpp>

class HorizonStabilizer{
    public:
    cv::Mat stabilize(
        const cv::Mat& frame,
        double rollDegrees
    );
};