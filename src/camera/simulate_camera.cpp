// Ananda Sangli, 08/10/2026, camera simulation executable
#include <fstream>
#include <iostream>
#include <iomanip>
#include <opencv2/opencv.hpp>
#include "../../include/camera/CameraSimulator.hpp"

using namespace std;
using namespace cv;

int main() {
    VideoCapture cap("videos/input.mp4");
    if(!cap.isOpened()) {
        cerr << "Error: Could not open input video.\n";
        return 1;
    }

    int width = static_cast<int>(cap.get(CAP_PROP_FRAME_WIDTH));
    int height = static_cast<int>(cap.get(CAP_PROP_FRAME_HEIGHT));
    double fps = cap.get(CAP_PROP_FPS);

    if(fps <= 0) {
        cerr << "Error: Invalid FPS.\n";
        return 1;
    }

    VideoWriter writer("output/simulated_camera.mp4", VideoWriter::fourcc('m','p','4','v'), fps, Size(width, height));

    if(!writer.isOpened()) {
        cerr << "Error: Could not create output video.\n";
        return 1;
    }

    // create IMU csv file
    ofstream imuFile("output/simulated_imu.csv");
    if(!imuFile.is_open()) {
        cerr << "Error: Could not create IMU CSV file.\n";
        return 1;
    }
    imuFile << "timestamp,roll_degrees\n";                  // header

    // simulated camera motion: 8 degrees amplitude, 0.4 Hz frequency
    CameraSimulator cameraSimulator(8.0, 0.4);

    Mat frame;
    int frameNumber = 0;

    while(cap.read(frame)) {
        double timestamp = frameNumber / fps;
        double roll = cameraSimulator.getRoll(timestamp);
        Mat simulated = cameraSimulator.applyRoll(frame, timestamp);
        
        // save corresponding IMU measurement (in this simulator, IMU measurements are perfect and exactly time-synchronized with the frame)
        imuFile << fixed << setprecision(6) << timestamp << "," << roll << "\n";

        // displaying simulated camera motion
        putText(simulated, "Simulated Camera Roll: " + to_string(roll) + " deg", Point(20, 40), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 255, 0), 2);
        writer.write(simulated);
        imshow("Simulated Camera", simulated);
        
        if(waitKey(1) == 'q') break;
        frameNumber++;
    }
    cap.release();
    writer.release();
    imuFile.close();
    destroyAllWindows();
    cout << "Simulation complete.\n"
         << "IMU data saved to: output/simulated_imu.csv\n"
         << "Simulated video saved to: output/simulated_camera.mp4\n";
    return 0;
}
        