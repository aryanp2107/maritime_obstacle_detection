# Ananda Sangli, 08/01/26, CMake file for imu-stabilization project
cmake_minimum_required(VERSION 3.16)

project(IMUStabilization)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

include_directories(
    include
    ${OpenCV_INCLUDE_DIRS}
)


# executable 1: camera simulation
add_executable(
    simulate_camera

    src/camera/simulate_camera.cpp
    src/camera/CameraSimulator.cpp
)

target_link_libraries(
    simulate_camera
    ${OpenCV_LIBS}
)


# executable 2: imu stabilization
add_executable(
    imu_stabilizer

    main.cpp
    src/imu/FakeIMU.cpp
    src/stabilization/HorizonStabilizer.cpp
)

target_link_libraries(
    imu_stabilizer
    ${OpenCV_LIBS}
)