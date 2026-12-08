#pragma once

#include <QProcessEnvironment>
#include <QString>

struct EngineSettings {
    QString modelPath;
    QString knowledgeDir;
    QString indexDir;
    QString systemPrompt = "Eres JULIA, una asistente local. Responde en español, de forma clara y concisa.";
    int context = 2048;
    int maxTokens = 256;
    int threads = 4;
    int batch = 256;
    int gpuLayers = 0;
    int topK = 40;
    double topP = 0.95;
    double temperature = 0.0;
};

// Reads MVP configuration without modifying it. Explicit C++ model override
// keeps experiments independent of the user's existing configuration.
bool loadEngineSettings(const QProcessEnvironment &env, EngineSettings *settings, QString *error);
