#include "file_tools.h"

#include <QDir>
#include <QFile>
#include <QTemporaryDir>
#include <QtTest>

class FileToolsTest : public QObject {
    Q_OBJECT
private slots:
    void listsSelectedProject();
    void rejectsPathsOutsideProject();
    void readsAndCreatesWithoutOverwrite();
    void rejectsSensitiveSymlinksAndBinary();
    void editsOverwritesAndDeletes();
};

void FileToolsTest::listsSelectedProject() {
    QTemporaryDir root;
    QFile file(root.filePath("hola.txt")); QVERIFY(file.open(QIODevice::WriteOnly)); file.close();
    QVERIFY(QDir().mkdir(root.filePath("carpeta")));
    QFile hidden(root.filePath(".env")); QVERIFY(hidden.open(QIODevice::WriteOnly)); hidden.close();
    const auto result = FileTools::listDirectory(root.path());
    QVERIFY(result.ok);
    QVERIFY(result.text.contains("hola.txt"));
    QVERIFY(result.text.contains("carpeta"));
    QVERIFY(!result.text.contains(".env"));
}

void FileToolsTest::readsAndCreatesWithoutOverwrite() {
    QTemporaryDir root;
    QVERIFY(QDir().mkdir(root.filePath("src")));
    auto created = FileTools::createFile(root.path(), "src/hola.txt", "hola ñ\n");
    QVERIFY2(created.ok, qPrintable(created.text));
    auto read = FileTools::readFile(root.path(), "src/hola.txt");
    QVERIFY2(read.ok, qPrintable(read.text));
    QVERIFY(read.text.contains("hola ñ"));
    QVERIFY(!FileTools::createFile(root.path(), "src/hola.txt", "reemplazo").ok);
    QFile file(root.filePath("src/hola.txt")); QVERIFY(file.open(QIODevice::ReadOnly));
    QCOMPARE(file.readAll(), QByteArray("hola ñ\n"));
    QVERIFY(!FileTools::createFile(root.path(), "nuevo.txt", QString(256 * 1024 + 1, 'a')).ok);
    QVERIFY(!QFile::exists(root.filePath("nuevo.txt")));
}

void FileToolsTest::rejectsSensitiveSymlinksAndBinary() {
    QTemporaryDir root, outside;
    QFile secret(root.filePath(".env")); QVERIFY(secret.open(QIODevice::WriteOnly)); secret.write("secreto"); secret.close();
    QVERIFY(!FileTools::readFile(root.path(), ".env").ok);
    QVERIFY(!FileTools::createFile(root.path(), "secrets.json", "secreto").ok);
    QFile binary(root.filePath("binary")); QVERIFY(binary.open(QIODevice::WriteOnly)); binary.write(QByteArray("a\0b", 3)); binary.close();
    QVERIFY(!FileTools::readFile(root.path(), "binary").ok);
    QVERIFY(QFile::link(outside.path(), root.filePath("enlace")));
    QVERIFY(!FileTools::createFile(root.path(), "enlace/salida.txt", "no").ok);
    QVERIFY(!QFile::exists(outside.filePath("salida.txt")));
    QVERIFY(!FileTools::readFile(root.path(), "../secreto").ok);
}

void FileToolsTest::editsOverwritesAndDeletes() {
    QTemporaryDir root;
    QVERIFY(QDir().mkdir(root.filePath("src")));
    QVERIFY(FileTools::createFile(root.path(), "src/notas.txt", "hola mundo\n").ok);
    QVERIFY(FileTools::editFile(root.path(), "src/notas.txt", "hola", "adiós").ok);
    QCOMPARE(FileTools::readFile(root.path(), "src/notas.txt").text.contains("adiós mundo"), true);
    QVERIFY(!FileTools::editFile(root.path(), "src/notas.txt", "no-existe", "x").ok);
    QVERIFY(FileTools::writeFile(root.path(), "src/notas.txt", "nuevo\n").ok);
    QCOMPARE(FileTools::readFile(root.path(), "src/notas.txt").text.contains("nuevo"), true);
    QVERIFY(!FileTools::writeFile(root.path(), ".git/config", "x").ok);
    QVERIFY(FileTools::deleteFile(root.path(), "src/notas.txt").ok);
    QVERIFY(!QFile::exists(root.filePath("src/notas.txt")));
    QVERIFY(!FileTools::deleteFile(root.path(), "src").ok);
}

void FileToolsTest::rejectsPathsOutsideProject() {
    QTemporaryDir root, outside;
    QVERIFY(!FileTools::listDirectory(root.path(), "../").ok);
    QVERIFY(!FileTools::listDirectory(root.path(), outside.path()).ok);
    QVERIFY(QFile::link(outside.path(), root.filePath("link")));
    QVERIFY(!FileTools::listDirectory(root.path(), "link").ok);
}

QTEST_MAIN(FileToolsTest)
#include "file_tools_test.moc"
