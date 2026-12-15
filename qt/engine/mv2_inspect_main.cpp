#include "mv2_preflight.h"
#include "mv2_writer.h"

#include <QCoreApplication>
#include <QFile>
#include <QJsonDocument>
#include <QTextStream>

int main(int argc, char **argv) {
    QCoreApplication app(argc, argv);
    const auto args = app.arguments();
    if (args.size() == 4 && (args[1] == "--write-segment" || args[1] == "--recreate-memory")) {
        const bool segment = args[1] == "--write-segment";
        QFile input(args[2]);
        constexpr qint64 maxInput = 90 * 1024 * 1024;
        if (!input.open(QIODevice::ReadOnly) || input.size() > maxInput) {
            QTextStream(stderr) << "El JSON de frames no es accesible o supera el límite." << Qt::endl;
            return 1;
        }
        const auto data = input.read(maxInput + 1);
        const auto document = QJsonDocument::fromJson(data);
        if (data.size() > maxInput || (segment ? !document.isArray() : !document.isObject())) {
            QTextStream(stderr) << "El JSON no tiene el formato esperado." << Qt::endl;
            return 1;
        }
        const auto error = segment ? writeMv2Segment(args[3], document.array())
                                   : recreateMv2Memory(args[3], document.object());
        if (!error.isEmpty()) {
            QTextStream(stderr) << error << Qt::endl;
            return 1;
        }
        return 0;
    }
    const bool exportFrames = args.size() == 3 && args[1] == "--export-frames";
    if (args.size() != 2 && !exportFrames) {
        QTextStream(stderr) << "Uso: genesys-da-mv2-inspect [--export-frames] DIRECTORIO_MEMORIA\n"
                               "     genesys-da-mv2-inspect --write-segment FRAMES.json NUEVO.mv2\n"
                               "     genesys-da-mv2-inspect --recreate-memory EXPORTACION.json NUEVO_DIRECTORIO" << Qt::endl;
        return 2;
    }
    const auto report = inspectMv2Memory(args.last(), exportFrames);
    QTextStream(stdout) << QJsonDocument(report).toJson(QJsonDocument::Indented) << Qt::flush;
    return report.value("ok").toBool() ? 0 : 1;
}
