//
// Created by Ali Hamdy on 22/11/2026.
//

#ifndef OBJECTDETECTION_H
#define OBJECTDETECTION_H
#include <iostream>
#include <opencv2/opencv.hpp>
#include <net.h>

class ObjectDetection {
private:
    struct Detection
    {
        cv::Rect box;     // x, y, width, height in original frame pixels
        int      classId; // index into CLASS_NAMES
        float    score;   // confidence, 0..1
    };

    void frameProcessing();
    void Draw();
    std::vector<Detection> NonMaxSupp(std::vector<Detection> x);
    std::vector<cv::Mat> frames ;
    std::vector<cv::Mat> GetFrames(int FrameQuant);
    std::vector<Detection> DecodeFrame(const ncnn::Mat& output,const cv::Size& frameSize);

    ncnn::Net Model;

    std::vector<Detection> x;

    const float mean[3] = {0.f, 0.f, 0.f};
    const float norm[3] = {
        1.f / 255.f,
        1.f / 255.f,
        1.f / 255.f
    };



    static inline const std::vector<std::string> CLASS_NAMES = {
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
        "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
        "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
        "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
        "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
        "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
        "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
        "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
        "hair drier", "toothbrush"
    };
public:
    std::string Detect();
    ObjectDetection();
    ~ObjectDetection();


};



#endif //OBJECTDETECTION_H
