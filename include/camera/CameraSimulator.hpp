// Ananda Sangli, 08/10/2026, header file for CameraSimulator class
// simulates a known roll(t) to the stable input video
#pragma once

#include <opencv2/opencv.hpp>

class CameraSimulator{
    public:
        CameraSimulator(
            double amplitudeDegrees,
            double frequencyHz
        );

        // apply a known roll(t) to the input frame
        cv::Mat applyRoll(
            const cv::Mat& frame,
            double timeSeconds
        );

        // return the simulated roll angle at a given time
        double getRoll(double timeSeconds) const;


    private:
        double amplitudeDegrees_;
        double frequencyHz_;
};