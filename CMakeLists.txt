cmake_minimum_required(VERSION 3.16)

project(IMUStabilization)

set(CMAKE_CXX_STANDARD 17)

find_package(OpenCV REQUIRED)

include_directories(
    include
    ${OpenCV_INCLUDE_DIRS}
)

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