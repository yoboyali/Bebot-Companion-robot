cmake_minimum_required(VERSION 3.20)

project(Bebot_Companion_robot)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp")
set(OpenMP_CXX_LIB_NAMES "omp")

set(OpenMP_omp_LIBRARY
        "/opt/homebrew/opt/libomp/lib/libomp.dylib"
)

set(OpenMP_CXX_INCLUDE_DIR
        "/opt/homebrew/opt/libomp/include"
)

find_package(OpenMP REQUIRED COMPONENTS CXX)

find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(ncnn REQUIRED)
find_package(OpenCV REQUIRED)

add_executable(Bebot_Companion_robot
        main.cpp
        Pi/Vision/ObjectDetection.h
        Pi/Vision/ObjectDetection.cpp
        Pi/brain/OllamaBrain.cpp
        Pi/brain/OllamaBrain.h
        ollama-hpp/ollama.hpp
)

target_link_libraries(Bebot_Companion_robot
        PRIVATE
        ncnn
        OpenMP::OpenMP_CXX
        ${OpenCV_LIBS}
)
target_include_directories(Bebot_Companion_robot
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/ollama-hpp
)
