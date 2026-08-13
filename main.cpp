// Ananda Sangli, 08/10/2026, main file for the IMU stabilization pipeline
#include <opencv2/opencv.hpp>
#include <iostream>
#include "include/imu/FakeIMU.hpp"
#include "include/stabilization/HorizonStabilizer.hpp"

int main() {
    // cv::VideoCapture cap("videos/input.mp4");
    cv::VideoCapture cap("output/simulated_camera.mp4");

    // check if the video is opened
    if(!cap.isOpened()) {
        std::cout << "Could not open video.\n";
        return -1;
    }

    int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double fps = cap.get(cv::CAP_PROP_FPS);

    cv::VideoWriter writer(
        "output/stabilized.mp4",
        cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
        fps,
        cv::Size(width, height)
    );

    FakeIMU imu;
    HorizonStabilizer stabilizer;
    cv::Mat frame;
    int frameNumber = 0;

    while(cap.read(frame)){
        double t = frameNumber / fps;
        double roll = imu.getRoll(t);
        cv::Mat stabilized = stabilizer.stabilize(frame, roll);
        cv::putText(
            stabilized,
            "Synthetic Roll: " + std::to_string(roll),
            cv::Point(20,40),
            cv::FONT_HERSHEY_SIMPLEX,
            0.8,
            cv::Scalar(0,255,0),
            2
        );
        writer.write(stabilized);
        cv::imshow("Stabilized", stabilized);

        if(cv::waitKey(1)==27) break;
        frameNumber++;
    }

    cap.release();
    writer.release();
    cv::destroyAllWindows();
    return 0;
}