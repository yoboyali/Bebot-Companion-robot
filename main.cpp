#include <iostream>

#include "Pi/Vision/ObjectDetection.h"

int main()
{

    std::string Input;
    ObjectDetection obj1;
    while (true) {
        std::cout<<"Input: ";
        std::cin>>Input;
        if (Input == "test") {
            obj1.Detect();
        }
        if (Input == "q") {
            break;
        }
    }
}
