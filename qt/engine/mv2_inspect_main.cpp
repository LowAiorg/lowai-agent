#include "mv2_preflight.h"

#include <QCoreApplication>
#include <QJsonDocument>
#include <QTextStream>

int main(int argc, char **argv) {
    QCoreApplication app(argc, argv);
    if (app.arguments().size() != 2) {
        QTextStream(stderr) << "Uso: julia-mv2-inspect DIRECTORIO_MEMORIA" << Qt::endl;
        return 2;
    }
    const auto report = inspectMv2Memory(app.arguments().at(1));
    QTextStream(stdout) << QJsonDocument(report).toJson(QJsonDocument::Indented) << Qt::flush;
    return report.value("ok").toBool() ? 0 : 1;
}
