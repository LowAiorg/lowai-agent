#pragma once

#include <QDialog>
#include <QJsonArray>
#include <QProcess>

class QComboBox;
class QLabel;
class QProgressBar;
class QPushButton;

class ModelDialog : public QDialog {
    Q_OBJECT
public:
    ModelDialog(QString downloader, QString directory, bool canActivate,
                const QString &backend = QStringLiteral("cpu"), QWidget *parent = nullptr);
    QString selectedBackend() const;
    void useCpuOnly();
    void setCurrentModelPath(const QString &path);
signals:
    void modelSelected(const QString &path);
protected:
    void reject() override;
private:
    void startList();
    void startOperation(bool verify);
    void updateUi();
    void finished(int exitCode, QProcess::ExitStatus exitStatus);
    void cancelProcess();
    void refreshModelLabels();
    QString modelPath() const;
    QString modelPathFor(int index) const;
    QString currentModelPath_;
    QString downloader_;
    QString directory_;
    QString mode_;
    QByteArray stderr_;
    QByteArray stdout_;
    QJsonArray models_;
    bool canActivate_ = false;
    bool closeWhenDone_ = false;
    QProcess process_;
    QComboBox *modelsBox_ = nullptr;
    QComboBox *backendBox_ = nullptr;
    QLabel *details_ = nullptr;
    QLabel *directoryLabel_ = nullptr;
    QLabel *status_ = nullptr;
    QProgressBar *progress_ = nullptr;
    QPushButton *localModel_ = nullptr;
    QPushButton *download_ = nullptr;
    QPushButton *activate_ = nullptr;
    QPushButton *confirm_ = nullptr;
    QPushButton *browse_ = nullptr;
    QPushButton *cancel_ = nullptr;
};
