// Ananda Sangli, 08/01/2026, implementation file for HorizonStabilizer class
#include "../../include/stabilization/HorizonStabilizer.hpp"

cv::Mat HorizonStabilizer::stabilize(const cv::Mat& frame, double rollDegrees){
    cv::Point2f center(
        frame.cols / 2.0f,
        frame.rows / 2.0f
    );

    // negative roll compensates camera rotation
    cv::Mat rotation = cv::getRotationMatrix2D(center, -rollDegrees, 1.0);

    cv::Mat output;

    // apply affine transformation (rot, trans, scale) thru 2x3 matrix
    cv::warpAffine(frame, output, rotation, frame.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);

    return output;
}