//
// Created by Ali Hamdy on 26/11/2026.
//

#ifndef OLLAMABRAIN_H
#define OLLAMABRAIN_H
#include "ollama.hpp"


class OllamaBrain {
public:
    std::string Talk_About_Object(std::string object);
    std::string Reply(std::string input);
};



#endif //OLLAMABRAIN_H
