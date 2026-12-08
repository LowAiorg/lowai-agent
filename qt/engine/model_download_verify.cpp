#include "model_download.h"

namespace ModelDownload {
bool validPayload(const QByteArray &magic, const QByteArray &digestHex, const QString &expectedSha) {
    return magic == "GGUF" && digestHex == expectedSha.toLatin1();
}
}
