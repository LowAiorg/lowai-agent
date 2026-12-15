#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLibrary>
#include <QProcess>
#include <QSocketNotifier>
#include <QTextStream>
#include <QTimer>
#include <memory>
#include <unistd.h>

namespace {
int fail(const QString &message) {
    QTextStream(stderr) << message << Qt::endl;
    return 1;
}

// Vosk is optional. Resolve its stable C interface without a link-time dependency.
struct Vosk {
    QLibrary library;
    void *(*modelNew)(const char *) = nullptr;
    void (*modelFree)(void *) = nullptr;
    void *(*recognizerNew)(void *, float) = nullptr;
    void (*recognizerFree)(void *) = nullptr;
    int (*accept)(void *, const char *, int) = nullptr;
    const char *(*result)(void *) = nullptr;
    const char *(*finalResult)(void *) = nullptr;

    template<class Function> bool resolve(Function &function, const char *name) {
        function = reinterpret_cast<Function>(library.resolve(name));
        return function != nullptr;
    }

    bool load(const QString &path) {
        library.setFileName(path);
        return library.load() &&
               resolve(modelNew, "vosk_model_new") && resolve(modelFree, "vosk_model_free") &&
               resolve(recognizerNew, "vosk_recognizer_new") && resolve(recognizerFree, "vosk_recognizer_free") &&
               resolve(accept, "vosk_recognizer_accept_waveform") &&
               resolve(result, "vosk_recognizer_result") && resolve(finalResult, "vosk_recognizer_final_result");
    }
};

QString audioSource() {
    const auto configured = qEnvironmentVariable("GENESYS_AUDIO_SOURCE");
    if (!configured.isEmpty()) return configured;
    QProcess pactl;
    pactl.start("pactl", {"get-default-source"});
    if (pactl.waitForFinished(2000) && pactl.exitCode() == 0) {
        const auto source = QString::fromUtf8(pactl.readAllStandardOutput()).trimmed();
        if (!source.endsWith(".monitor")) return source;
    }
    if (pactl.state() != QProcess::NotRunning) {
        pactl.kill();
        pactl.waitForFinished(500);
        return {};
    }
    pactl.start("pactl", {"list", "short", "sources"});
    if (pactl.waitForFinished(2000) && pactl.exitCode() == 0) {
        for (const auto &line : pactl.readAllStandardOutput().split('\n')) {
            const auto source = line.split('\t').value(1);
            if (!source.isEmpty() && !source.endsWith(".monitor")) return QString::fromUtf8(source);
        }
    }
    return {};
}
}

int main(int argc, char **argv) {
    QCoreApplication app(argc, argv);
    const auto home = qEnvironmentVariable("GENESYS_HOME", QDir::homePath() + "/.local/share/genesys-da");
    const auto fallbackLibrary = home + "/python/vosk/libvosk.so";
    const auto fallbackModel = home + "/models/vosk-model-small-es-0.42";
    const auto libraryPath = qEnvironmentVariable("GENESYS_VOSK_LIB",
        QFileInfo::exists("/usr/lib/genesys-da/libvosk.so") ? "/usr/lib/genesys-da/libvosk.so" : fallbackLibrary);
    const auto modelPath = qEnvironmentVariable("GENESYS_VOSK_MODEL",
        QFileInfo("/usr/share/genesys-da/vosk-model-small-es-0.42").isDir()
            ? "/usr/share/genesys-da/vosk-model-small-es-0.42" : fallbackModel);

    Vosk vosk;
    if (!QFileInfo(modelPath).isDir() || !vosk.load(libraryPath))
        return fail("Falta Vosk o su modelo de voz. Configura GENESYS_VOSK_LIB y GENESYS_VOSK_MODEL.");
    void (*setLogLevel)(int) = nullptr;
    if (vosk.resolve(setLogLevel, "vosk_set_log_level")) setLogLevel(-1);
    std::unique_ptr<void, decltype(vosk.modelFree)> model(
        vosk.modelNew(QFile::encodeName(modelPath).constData()), vosk.modelFree);
    if (!model) return fail("No se pudo cargar el modelo de voz.");
    std::unique_ptr<void, decltype(vosk.recognizerFree)> recognizer(
        vosk.recognizerNew(model.get(), 16000), vosk.recognizerFree);
    if (!recognizer) return fail("No se pudo iniciar el reconocedor de voz.");

    const auto source = audioSource();
    if (source.isEmpty()) return fail("No se encontró un micrófono mediante pactl.");

    QProcess capture;
    capture.setStandardErrorFile(QProcess::nullDevice());
    QSocketNotifier stopRequest(STDIN_FILENO, QSocketNotifier::Read);
    QTimer limit;
    limit.setSingleShot(true);
    bool stopping = false;
    bool invalidAudio = false;
    QByteArray remainder;
    QStringList pieces;
    const auto collect = [&pieces](const char *json) {
        if (!json) return;
        const auto text = QJsonDocument::fromJson(json).object().value("text").toString().trimmed();
        if (!text.isEmpty()) pieces.append(text);
    };
    const auto stop = [&] {
        stopping = true;
        stopRequest.setEnabled(false);
        capture.terminate();
        QTimer::singleShot(1500, &capture, [&capture] {
            if (capture.state() != QProcess::NotRunning) capture.kill();
        });
    };
    const auto consume = [&] {
        remainder += capture.readAllStandardOutput();
        const int length = int(remainder.size() - remainder.size() % 2);
        if (!length || invalidAudio) {
            if (invalidAudio) remainder.clear();
            return;
        }
        const int result = vosk.accept(recognizer.get(), remainder.constData(), length);
        remainder.remove(0, length);
        if (result < 0) {
            invalidAudio = true;
            stop();
        } else if (result > 0) {
            collect(vosk.result(recognizer.get()));
        }
    };
    QObject::connect(&stopRequest, &QSocketNotifier::activated, &capture, stop);
    QObject::connect(&limit, &QTimer::timeout, &capture, stop);
    QObject::connect(&capture, &QProcess::readyReadStandardOutput, &app, consume);
    QObject::connect(&capture, &QProcess::errorOccurred, &app, [&](QProcess::ProcessError error) {
        if (error == QProcess::FailedToStart) app.exit(fail("No se pudo iniciar parec."));
    });
    QObject::connect(&capture, qOverload<int, QProcess::ExitStatus>(&QProcess::finished),
                     &app, [&](int code, QProcess::ExitStatus status) {
        consume();
        if (invalidAudio || (!stopping && (status != QProcess::NormalExit || code != 0))) {
            app.exit(fail("No se pudo captar o transcribir el audio."));
            return;
        }
        collect(vosk.finalResult(recognizer.get()));
        QTextStream(stdout) << QJsonDocument(QJsonObject{{"text", pieces.join(' ')}})
                                   .toJson(QJsonDocument::Compact) << Qt::endl;
        app.quit();
    });
    capture.start("parec", {"--raw", "--format=s16le", "--rate=16000", "--channels=1", "--device", source});
    limit.start(120000);
    return app.exec();
}
