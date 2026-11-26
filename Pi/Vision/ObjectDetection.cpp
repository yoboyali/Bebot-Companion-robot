
#include "ObjectDetection.h"

ObjectDetection::ObjectDetection()
{
    const std::string modelPath =
        "/Users/alihamdy/Bebot Companion robot/YoloModels/";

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


std::string ObjectDetection::Detect()
{
    frames = GetFrames(100);
    if (frames.empty())
    {
        std::cerr << "No frames captured." << std::endl;
        return NULL;
    }
    frameProcessing();
    //Draw();
    return CLASS_NAMES[x[0].classId];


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

      //  cv::imshow("Webcam", frame);
       // cv::waitKey(1);

        capturedFrames.push_back(frame);
    }

    cam.release();

    cv::destroyAllWindows();
    cv::waitKey(1);

    return capturedFrames;
}


void ObjectDetection::frameProcessing()
{
    std::vector<Detection> detections;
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

        detections = DecodeFrame(output , frames[0].size());
        NonMaxSupp(detections);

    }


}

void ObjectDetection::Draw()
{
    if (x.empty()) {
        std::cout<<"Detections empty"<<std::endl;
    }
    for (int i = 0 ; i < frames.size() ; i++) {
        for (int j = 0 ; j < x.size() ; j++) {
            cv::rectangle(frames[i] , x[j].box , cv::Scalar(0.0 , 0.0 , 255.0) , 3.0 );
            cv::putText(frames[i] , CLASS_NAMES[x[j].classId] , {x[j].box.x - 10 , x[j].box.y} ,cv::FONT_HERSHEY_SIMPLEX | cv::FONT_ITALIC, 1.2 , cv::Scalar(0.0 , 0.0 , 0.0) ,2);
        }
        cv::imshow("Frame" , frames[i]);
        cv::waitKey(1);
    }
    cv::destroyAllWindows();
    cv::waitKey(1);
}

std::vector<ObjectDetection::Detection> ObjectDetection::NonMaxSupp(std::vector<Detection> detections)
{
    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> classIds;
    std::vector<Detection> FinalDetections;

    for (const auto& det : detections) {
        boxes.push_back(det.box);
        scores.push_back(det.score);
        classIds.push_back(det.classId);
    }

    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, scores, 0.4f, 0.45f, indices);

    for (int i : indices) {
        cv::Rect finalBox = boxes[i];
        float finalScore = scores[i];
        int finalClassId = classIds[i];
        FinalDetections.push_back({finalBox, finalClassId, finalScore});
    }
    x = FinalDetections;
    return FinalDetections;
}

std::vector<ObjectDetection::Detection> ObjectDetection::DecodeFrame(const ncnn::Mat &output, const cv::Size &frameSize)
{
    constexpr int   INPUT_SIZE     = 320;
    constexpr int   NUM_CLASSES    = 80;
    constexpr float CONF_THRESHOLD = 0.4f;

    std::vector<Detection> detections;

    if (output.h != 4 + NUM_CLASSES)
    {
        std::cerr << "Unexpected output shape: " << output.w << " x " << output.h << std::endl;
        return detections;
    }

    const float scaleX = frameSize.width  / static_cast<float>(INPUT_SIZE);
    const float scaleY = frameSize.height / static_cast<float>(INPUT_SIZE);
    const cv::Rect frameRect(0, 0, frameSize.width, frameSize.height);

    for (int i = 0; i < output.w; i++)
    {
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

        float cx = output.row(0)[i];
        float cy = output.row(1)[i];
        float w  = output.row(2)[i];
        float h  = output.row(3)[i];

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

