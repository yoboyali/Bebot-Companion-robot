
#include "ObjectDetection.h"

ObjectDetection::ObjectDetection()
{
    const std::string modelPath =
        "/Users/alihamdy/Bebot Companion robot/YolloModels/";

    int paramResult = Model.load_param(
        (modelPath + "model.ncnn.param").c_str()
    );

    int modelResult = Model.load_model(
        (modelPath + "model.ncnn.bin").c_str()
    );

    if (paramResult != 0 || modelResult != 0)
    {
        std::cerr << "Failed to load NCNN model." << std::endl;
    }
}

ObjectDetection::~ObjectDetection() = default;


void ObjectDetection::Detect()
{
    frames = GetFrames(5);

    if (frames.empty())
    {
        std::cerr << "No frames captured." << std::endl;
        return;
    }

    frameProcessing();
}


std::vector<cv::Mat> ObjectDetection::GetFrames(int frameQuant)
{
    cv::VideoCapture cam(0);
    std::vector<cv::Mat> capturedFrames;

    if (!cam.isOpened())
    {
        std::cerr << "Failed to open camera." << std::endl;
        return capturedFrames;
    }

    for (int i = 0; i < frameQuant; i++)
    {
        cv::Mat frame;
        cam >> frame;

        if (frame.empty())
            break;

        cv::flip(frame, frame, 1);

        cv::imshow("Webcam", frame);
        cv::waitKey(1);

        capturedFrames.push_back(frame);
    }

    cam.release();

    cv::destroyAllWindows();
    cv::waitKey(1);

    return capturedFrames;
}


void ObjectDetection::frameProcessing()
{
    for (const cv::Mat& frame : frames)
    {
        cv::Mat rgb;

        cv::cvtColor(
            frame,
            rgb,
            cv::COLOR_BGR2RGB
        );

        ncnn::Mat input = ncnn::Mat::from_pixels_resize(
            rgb.data,
            ncnn::Mat::PIXEL_RGB,
            rgb.cols,
            rgb.rows,
            320,
            320
        );

        input.substract_mean_normalize(mean, norm);

        ncnn::Extractor extractor = Model.create_extractor();

        int inputResult = extractor.input("in0", input);

        if (inputResult != 0)
        {
            std::cerr << "Failed to submit input: "
                      << inputResult << std::endl;
            continue;
        }

        ncnn::Mat output;

        int outputResult = extractor.extract("out0", output);

        if (outputResult != 0)
        {
            std::cerr << "Inference failed: "
                      << outputResult << std::endl;
            continue;
        }

        DecodeFrame(output);
    }
}

// ObjectDetection.cpp
std::vector<Detection> ObjectDetection::DecodeFrame(const ncnn::Mat& output,
                                                    const cv::Size& frameSize)
{
    constexpr int   INPUT_SIZE     = 320;   // must match the export size
    constexpr int   NUM_CLASSES    = 80;
    constexpr float CONF_THRESHOLD = 0.4f;

    std::vector<Detection> detections;

    if (output.h != 4 + NUM_CLASSES)        // expect 84 rows; wrong layout otherwise
    {
        std::cerr << "Unexpected output shape: " << output.w << " x " << output.h << std::endl;
        return detections;
    }

    const float scaleX = frameSize.width  / static_cast<float>(INPUT_SIZE);
    const float scaleY = frameSize.height / static_cast<float>(INPUT_SIZE);
    const cv::Rect frameRect(0, 0, frameSize.width, frameSize.height);

    for (int i = 0; i < output.w; i++)
    {
        // best class for this candidate
        float bestScore = 0.f;
        int   bestClass = -1;
        for (int j = 4; j < 4 + NUM_CLASSES; j++)
        {
            float s = output.row(j)[i];
            if (s > bestScore)
            {
                bestScore = s;
                bestClass = j - 4;
            }
        }
        if (bestScore < CONF_THRESHOLD)
            continue;

        // center format (in 320x320 input pixels)
        float cx = output.row(0)[i];
        float cy = output.row(1)[i];
        float w  = output.row(2)[i];
        float h  = output.row(3)[i];

        // to top-left corner, then scale to the original frame
        float x = (cx - w / 2.f) * scaleX;
        float y = (cy - h / 2.f) * scaleY;

        cv::Rect box(static_cast<int>(x), static_cast<int>(y),
                     static_cast<int>(w * scaleX), static_cast<int>(h * scaleY));
        box &= frameRect;                   // clamp to the image
        if (box.empty())
            continue;

        detections.push_back({box, bestClass, bestScore});
    }

    return detections;
}
