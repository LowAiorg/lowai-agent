#include "llama_session.h"
#include <QJsonDocument>
#include <QJsonObject>
#include <QTextStream>

int main() {
    EngineSettings settings;
    QString error;
    if (!loadEngineSettings(QProcessEnvironment::systemEnvironment(), &settings, &error)) {
        const QJsonObject failure{{"type", "error"}, {"text", error}};
        QTextStream(stdout) << QJsonDocument(failure).toJson(QJsonDocument::Compact) << Qt::endl;
        return 1;
    }
    return runLlamaSession(settings);
}
