#include <iostream>

#include "Pi/brain/OllamaBrain.h"
#include "Pi/Vision/ObjectDetection.h"

int main()
{

    std::string Input;
    ObjectDetection object_detection;
    OllamaBrain model;
    while (true) {
        std::cout<<"Input: ";
        std::cin>>Input;
        if (Input == "test") {
            std::string obj = object_detection.Detect();
            model.Talk_About_Object(obj);
        }
        if (Input == "q") {
            break;
        }
        else {
            model.Reply(Input);
        }
    }
}
