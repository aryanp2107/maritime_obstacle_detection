// Ananda Sangli, 08/01/2026, header file for FakeIMU class
// simulates an IMU sensor with a known roll(t)
#pragma once

class FakeIMU{
    public:
    double getRoll(double timeSeconds);              // return roll angles (deg)
};