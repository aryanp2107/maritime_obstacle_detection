// Ananda Sangli, 08/01/2026, implementation file for FakeIMU class
#include "../../include/imu/FakeIMU.hpp"
#include <cmath>

double FakeIMU::getRoll(double t){
    const double amplitude = 8.0;           // in deg
    const double frequency = 0.4;           // in Hz
    return amplitude * sin(2* M_PI * frequency * t);
}