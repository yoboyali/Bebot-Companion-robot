
cmake_minimum_required(VERSION 3.20)

project(Bebot_Companion_robot LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 1. Find dependencies
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(ncnn REQUIRED)
find_package(OpenCV REQUIRED)

# 2. Define executable
add_executable(Bebot_Companion_robot
        main.cpp
        Pi/Vision/ObjectDetection.h
        Pi/Vision/ObjectDetection.cpp
        Pi/brain/OllamaBrain.cpp
        Pi/brain/OllamaBrain.h
        ollama-hpp/ollama.hpp
)

# 3. Include directories
target_include_directories(Bebot_Companion_robot
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/ollama-hpp
        ${OpenCV_INCLUDE_DIRS}
)

# 4. Link dependencies
target_link_libraries(Bebot_Companion_robot
        PRIVATE
        ncnn
        OpenMP::OpenMP_CXX
        ${OpenCV_LIBS}


)
target_compile_definitions(Bebot_Companion_robot PRIVATE
        MODEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/YoloModels/"
)

