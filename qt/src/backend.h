#pragma once

#include <QJsonArray>
#include <QJsonObject>
#include <QObject>
#include <QProcess>
#include <QString>

// Client for the local JSON Lines inference process.
class Backend : public QObject {
    Q_OBJECT
public:
    explicit Backend(QObject *parent = nullptr);
    ~Backend() override;
    void start(const QString &program);
    void setPreferredBackend(const QString &backend) { preferredBackend_ = backend; }
    QString preferredBackend() const { return preferredBackend_; }
    bool switchBackend(const QString &backend);
    void setInitialModel(const QString &modelPath) { modelOverride_ = modelPath; preserveConfig_ = false; }
    bool sendChat(const QString &text, const QJsonArray &history,
                  const QJsonObject &memory = {}, const QJsonObject &forgotten = {},
                  const QString &conversation = {}, const QJsonObject &shared = {});
    bool rank(const QString &query, const QJsonArray &documents,
              const QJsonArray &ids = {}, const QString &scope = {},
              bool prune = false);
    bool prime(const QJsonArray &history, const QJsonObject &memory,
               const QJsonObject &forgotten, const QString &conversation,
               const QJsonObject &shared = {});
    bool sendPlan(const QString &system, const QString &text, const QString &id,
                  const QJsonObject &schema = {});
    bool indexProject(const QString &path);
    void setIndexDirectory(const QString &path) { indexDirectory_ = path; }
    void setKnowledgeDirectory(const QString &path) { knowledgeDirectory_ = path; }
    bool switchEngine(const QString &program);
    bool switchModel(const QString &modelPath);
    void cancel();
    enum class Activity { Offline, Loading, Ready, Generating, Indexing };
    Activity activity() const;
    QString readyStatus() const { return readyStatus_; }
    bool ready() const { return ready_; }
    bool busy() const { return busy_; }
    bool canSend() const { return !switching_ && (starting_ || ready_) && !busy_; }
    bool supportsModelSelection() const { return ready_ && !busy_ && !switching_ && cppEngine_; }
    bool canChooseModel() const { return !busy_ && !switching_; }
    bool supportsIndexing() const { return supportsModelSelection(); }

signals:
    void statusChanged(const QString &text);
    void memoryRecalled();
    void generationMeasured(qint64 generatedTokens, double tokensPerSecond, qint64 cachedTokens,
                            qint64 promptTokens, double prefillSeconds, const QString &finishReason);
    void answerDelta(const QString &text);
    void answerReceived(const QString &text);
    void generationCancelled();
    void rankingReceived(const QJsonArray &scores);
    void primedReceived(qint64 cachedTokens, double seconds);
    void memoryUpdated(const QJsonObject &memory);
    void planReceived(const QString &text);
    void indexCompleted(const QString &text);
    void requestFailed(const QString &text);
    void stateChanged();

private:
    void restartRunning(const QString &message);
    void readOutput();
    void reportMetrics(const QJsonObject &event);
    void handleLine(const QByteArray &line);
    bool writeRequest(const QByteArray &data);
    void fail(const QString &text);
    QProcess process_;
    QByteArray output_;
    QByteArray stderr_;
    QByteArray pending_;
    QString planId_;
    QString readyStatus_;
    QString startupError_;
    QString program_;
    QString modelOverride_;
    QString preferredBackend_;
    QString indexDirectory_;
    QString knowledgeDirectory_;
    int gpuLayers_ = 0;
    bool preserveConfig_ = false;
    bool ready_ = false;
    bool busy_ = false;
    bool speculative_ = false;
    bool starting_ = false;
    bool cancelRequested_ = false;
    bool switching_ = false;
    bool cppEngine_ = false;
    bool indexPending_ = false;
};
