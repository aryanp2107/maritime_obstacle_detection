cmake_minimum_required(VERSION 3.16)

project(IMUStabilization)

set(CMAKE_CXX_STANDARD 17)

find_package(OpenCV REQUIRED)

include_directories(
    include
    include/track
    ${OpenCV_INCLUDE_DIRS}
)

add_executable(
    imu_stabilizer

    src/main.cpp
    src/imu/FakeIMU.cpp
    src/stabilization/HorizonStabilizer.cpp
)

target_link_libraries(
    imu_stabilizer
    ${OpenCV_LIBS}
)

add_executable(
    track

    track.cpp
    src/track/SimpleTracker.cpp
    src/track/KalmanTracker.cpp
)

target_link_libraries(
    track
    ${OpenCV_LIBS}
)