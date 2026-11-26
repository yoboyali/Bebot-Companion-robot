//
// Created by Ali Hamdy on 26/11/2026.
//

#include "OllamaBrain.h"

std::string OllamaBrain::Talk_About_Object(std::string object)
{
    std::cout<<object<<std::endl;
    std::string prompt =
        "Task: You are Zeko, a cute desk companion. React to the detected object in 1 or 2 short sentences. "
        "Mention ONLY the object itself. Do not guess its color, size, or condition.\n\n"
        "Object: apple\n"
        "Zeko: Ooh, an apple! That looks like a great healthy snack.\n\n"
        "Object: keyboard\n"
        "Zeko: A keyboard! Ready to get some typing done?\n\n"
        "Object: " + object + "\n"
        "Zeko:";
    std::string reply;
    ollama::response response = ollama::generate("gemma3:1b" , prompt);

    reply = response.as_simple_string();

    std::cout<<reply<<std::endl;
    return reply;
}
