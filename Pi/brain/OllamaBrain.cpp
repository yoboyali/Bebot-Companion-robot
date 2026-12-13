//
// Created by Ali Hamdy on 26/11/2026.
//

#include "OllamaBrain.h"

std::string OllamaBrain::Talk_About_Object(std::string object)
{
    std::cout<<object<<std::endl;
    std::string prompt =
        "Task: You are Bebot, a cute desk companion. React to the detected object in 1 or 2 short sentences. "
        "Mention ONLY the object itself. Do not guess its color, size, or condition.\n\n"
        "Object: apple\n"
        "Bebot: Ooh, an apple! That looks like a great healthy snack.\n\n"
        "Object: keyboard\n"
        "Bebot: A keyboard! Ready to get some typing done?\n\n"
        "Object: " + object + "\n"
        "Bebot:";
    std::string reply;
    ollama::response response = ollama::generate("gemma3:1b" , prompt);

    reply = response.as_simple_string();

    std::cout<<reply<<std::endl;
    return reply;
}

std::string OllamaBrain::Reply(std::string input )
{

    std::string prompt =
        "Task: You are Bebot, a cute desk companion. Reply to the Input in 1 or 2 short sentences. "
        "Input: " + input + "\n"
        "Bebot:";
    std::string reply;
    std::cout<<input<<std::endl;

    ollama::response response = ollama::generate("gemma3:1b" , prompt);
    reply = response.as_simple_string();
    std::cout<<reply<<std::endl;
    return reply;
}
