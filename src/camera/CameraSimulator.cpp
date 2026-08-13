// Ananda Sangli, 08/10/2026,implementation file for CameraSimulator class
// simulates a known roll(t) to the stable input video
#include "../../include/camera/CameraSimulator.hpp"
#include <cmath>

using namespace std;
using namespace cv;

CameraSimulator::CameraSimulator(
    double amplitudeDegrees,
    double frequencyHz) 
    : amplitudeDegrees_(amplitudeDegrees),
    frequencyHz_(frequencyHz) {}

double CameraSimulator::getRoll(double timeSeconds) const {
    return amplitudeDegrees_ * sin(2 * M_PI * frequencyHz_ * timeSeconds);
}

Mat CameraSimulator::applyRoll(
    const Mat& frame,
    double timeSeconds) {
    double roll = getRoll(timeSeconds);
    Point2f center(
        frame.cols / 2.0f,
        frame.rows / 2.0f
    );
    Mat rotation = getRotationMatrix2D(center, roll, 1.0);
    Mat output;
    warpAffine(frame, output, rotation, frame.size(), INTER_LINEAR, BORDER_REPLICATE);
    return output;
}

// note: camera simulator knowsn the ground truth roll angle at each time step
// this is used to evaluate the performance of the horizon stabilization pipeline