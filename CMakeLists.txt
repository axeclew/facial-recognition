cmake_minimum_required(VERSION 3.16)
project(LocalFaceMatch VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# The face module is provided by opencv-contrib.
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui videoio objdetect face)

add_executable(local-face-match src/main.cpp)
target_link_libraries(local-face-match PRIVATE ${OpenCV_LIBS})

if(MSVC)
  target_compile_options(local-face-match PRIVATE /W4 /permissive-)
else()
  target_compile_options(local-face-match PRIVATE -Wall -Wextra -Wpedantic)
endif()
