#pragma once

#include <QJsonArray>
#include <QObject>
#include <QProcess>
#include <QString>

// Temporary adapter to the existing newline-delimited JSON backend.
class Backend : public QObject {
    Q_OBJECT
public:
    explicit Backend(QObject *parent = nullptr);
    ~Backend() override;
    void start(const QString &program);
    bool sendChat(const QString &text, const QJsonArray &history);
    bool sendPlan(const QString &system, const QString &text, const QString &id);
    bool indexProject(const QString &path);
    void setIndexDirectory(const QString &path) { indexDirectory_ = path; }
    bool switchModel(const QString &modelPath);
    void cancel();
    bool ready() const { return ready_; }
    bool busy() const { return busy_; }
    bool canSend() const { return !switching_ && (starting_ || ready_) && !busy_; }
    bool supportsModelSelection() const { return ready_ && !busy_ && !switching_ && cppEngine_; }
    bool supportsIndexing() const { return supportsModelSelection(); }

signals:
    void statusChanged(const QString &text);
    void answerReceived(const QString &text);
    void planReceived(const QString &text);
    void indexCompleted(const QString &text);
    void requestFailed(const QString &text);
    void stateChanged();

private:
    void readOutput();
    void handleLine(const QByteArray &line);
    bool writeRequest(const QByteArray &data);
    void fail(const QString &text);
    QProcess process_;
    QByteArray output_;
    QByteArray stderr_;
    QByteArray pending_;
    QString planId_;
    QString program_;
    QString modelOverride_;
    QString indexDirectory_;
    int gpuLayers_ = 0;
    bool preserveConfig_ = false;
    bool ready_ = false;
    bool busy_ = false;
    bool starting_ = false;
    bool cancelRequested_ = false;
    bool switching_ = false;
    bool cppEngine_ = false;
    bool indexPending_ = false;
};
