#include "agent_tools.h"
#include "tool_proposal.h"

#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QProcess>
#include <QStandardPaths>
#include <QTemporaryDir>
#include <QtTest>

namespace {

bool writeFile(const QString &path, const QByteArray &data) {
    QDir().mkpath(QFileInfo(path).absolutePath());
    QFile file(path);
    if (!file.open(QIODevice::WriteOnly)) return false;
    return file.write(data) == data.size();
}

QString readFile(const QString &path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return {};
    return QString::fromUtf8(file.readAll());
}

QJsonObject args(std::initializer_list<QPair<QString, QJsonValue>> values) {
    QJsonObject object;
    for (const auto &item : values) object.insert(item.first, item.second);
    return object;
}

AgentTools::Permissions allPermissions() {
    AgentTools::Permissions permissions;
    permissions.files = permissions.create = permissions.edit = permissions.remove = true;
    permissions.shell = permissions.git = permissions.network = permissions.mcp = true;
    permissions.host = permissions.sandbox = permissions.todo = true;
    return permissions;
}

AgentTools::Context contextFor(const QString &workspace, const QString &state,
                               const AgentTools::Permissions &permissions = allPermissions()) {
    AgentTools::Context context;
    context.workspace = workspace;
    context.stateDirectory = state;
    context.permissions = permissions;
    return context;
}

}  // namespace

class AgentToolsTest : public QObject {
    Q_OBJECT
private slots:
    void catalogPermissionsAndPlanSchema();
    void proposalValidationUsesCatalog();
    void filesEditWriteDeleteAndSearch();
    void fileToolsRejectSensitiveAndSymlinks();
    void permissionsDenyDangerousToolsByDefault();
    void shellTestsAndGit();
    void hostTools();
    void sandboxAndPersistentTodo();
    void mcpStdioServer();
    void networkFetchAndDownload();
};

void AgentToolsTest::catalogPermissionsAndPlanSchema() {
    const auto specs = AgentTools::allSpecs();
    const QStringList required{"fs.list", "fs.read", "fs.glob", "fs.grep", "fs.tree",
                               "fs.outline", "fs.create", "fs.write", "fs.edit", "fs.delete",
                               "shell.run", "project.tests", "run_build", "git.status",
                               "git.diff", "git.log", "git.branch", "git.add", "git.commit",
                               "git.push", "git.pull", "web.fetch", "web.download", "web.search",
                               "mcp.list", "mcp.call", "mcp.read_resource", "mcp.get_prompt",
                               "host.datetime", "host.memory", "host.disk", "host.cpu",
                               "host.network", "host.system", "host.temperature", "sandbox.run",
                               "todo.read", "todo.write"};
    QStringList names;
    for (const auto &spec : specs) names << spec.name;
    for (const auto &name : required) QVERIFY2(names.contains(name), qPrintable(name));

    const AgentTools::Permissions defaults;
    QVERIFY(defaults.allows("files"));
    QVERIFY(defaults.allows("create"));
    QVERIFY(defaults.allows("todo"));
    QVERIFY(!defaults.allows("edit"));
    QVERIFY(!defaults.allows("delete"));
    QVERIFY(!defaults.allows("shell"));
    QVERIFY(!defaults.allows("git"));
    QVERIFY(!defaults.allows("network"));
    QVERIFY(!defaults.allows("mcp"));
    QVERIFY(!defaults.allows("host"));
    QVERIFY(!defaults.allows("sandbox"));

    const auto defaultSchema = QString::fromUtf8(QJsonDocument(AgentTools::planSchema(defaults)).toJson(QJsonDocument::Compact));
    QVERIFY(defaultSchema.contains("fs.read"));
    QVERIFY(!defaultSchema.contains("shell.run"));
    QVERIFY(!defaultSchema.contains("mcp.call"));
    const auto fullSchema = QString::fromUtf8(QJsonDocument(AgentTools::planSchema(allPermissions())).toJson(QJsonDocument::Compact));
    for (const auto &name : required) QVERIFY2(fullSchema.contains(name), qPrintable(name));
}

void AgentToolsTest::proposalValidationUsesCatalog() {
    QVERIFY(ToolProposal::parse(R"json({"tool":"fs.delete","args":{"path":"a.txt"}})json").valid);
    QVERIFY(ToolProposal::parse(R"json({"tool":"shell.run","args":{"command":"printf hola"}})json").valid);
    QVERIFY(ToolProposal::parse(R"json({"tool":"sandbox.run","args":{"code":"print(1)"}})json").valid);
    QVERIFY(!ToolProposal::parse(R"json({"tool":"shell.run","args":{"path":"."}})json").valid);
    QVERIFY(!ToolProposal::parse(R"json({"tool":"fs.delete","args":{"path":"../secreto"}})json").valid);
    QVERIFY(!ToolProposal::parse(R"json({"tool":"fs.delete","args":{"path":"/etc/passwd"}})json").valid);
    QVERIFY(!ToolProposal::parse(R"json({"tool":"fs.delete","args":{"path":"a.txt","extra":true}})json").valid);
    QVERIFY(!ToolProposal::parse(R"json({"tool":"mcp.call","args":{"tool":"x","server":"evil"}})json").valid);
    QVERIFY(!ToolProposal::parse(R"json({"tool":"todo.write","args":{"items":[1,2]}})json").valid);
    QVERIFY(!ToolProposal::parse(R"json({"tool":"git.add","args":{"paths":"../x"}})json").valid);
}

void AgentToolsTest::filesEditWriteDeleteAndSearch() {
    QTemporaryDir workspace;
    QTemporaryDir state;
    QVERIFY(workspace.isValid() && state.isValid());
    const auto context = contextFor(workspace.path(), state.path());

    auto result = AgentTools::execute("fs.create", args({{"path", "notas.txt"}, {"content", "hola mundo\n"}}), context);
    QVERIFY2(result.ok, qPrintable(result.text));
    result = AgentTools::execute("fs.edit", args({{"path", "notas.txt"}, {"old", "hola"}, {"new", "adiós"}}), context);
    QVERIFY2(result.ok, qPrintable(result.text));
    QCOMPARE(readFile(workspace.filePath("notas.txt")), QString("adiós mundo\n"));
    QVERIFY(!AgentTools::execute("fs.edit", args({{"path", "notas.txt"}, {"old", "zzz"}, {"new", "x"}}), context).ok);

    result = AgentTools::execute("fs.write", args({{"path", "notas.txt"}, {"content", "contenido nuevo\n"}}), context);
    QVERIFY2(result.ok, qPrintable(result.text));
    QCOMPARE(readFile(workspace.filePath("notas.txt")), QString("contenido nuevo\n"));

    QVERIFY(writeFile(workspace.filePath("src/a.cpp"), "int need_help() {\n  return 42; // needle\n}\n"));
    QVERIFY(writeFile(workspace.filePath("src/b.py"), "def needle():\n    return 'needle'\n"));
    QVERIFY(writeFile(workspace.filePath("src/nested/c.txt"), "needle profundo\n"));

    result = AgentTools::execute("fs.grep", args({{"pattern", "needle"}, {"path", "src"}}), context);
    QVERIFY2(result.ok, qPrintable(result.text));
    QVERIFY(result.text.contains("src/a.cpp:2"));
    QVERIFY(result.text.contains("src/b.py:1"));

    result = AgentTools::execute("fs.glob", args({{"pattern", "**/*.cpp"}}), context);
    QVERIFY2(result.ok, qPrintable(result.text));
    QVERIFY(result.text.contains("src/a.cpp"));
    QVERIFY(!result.text.contains("src/b.py"));

    result = AgentTools::execute("fs.tree", args({{"depth", 2}}), context);
    QVERIFY2(result.ok, qPrintable(result.text));
    QVERIFY(result.text.contains("src/"));
    QVERIFY(result.text.contains("src/a.cpp"));

    result = AgentTools::execute("fs.outline", args({{"path", "src/a.cpp"}}), context);
    QVERIFY2(result.ok, qPrintable(result.text));
    QVERIFY(result.text.contains("need_help"));

    result = AgentTools::execute("fs.file_info", args({{"path", "notas.txt"}}), context);
    QVERIFY2(result.ok, qPrintable(result.text));
    QVERIFY(result.text.contains("Bytes:"));

    result = AgentTools::execute("fs.read", args({{"path", "../escape"}}), context);
    QVERIFY(!result.ok);

    result = AgentTools::execute("fs.delete", args({{"path", "notas.txt"}}), context);
    QVERIFY2(result.ok, qPrintable(result.text));
    QVERIFY(!QFile::exists(workspace.filePath("notas.txt")));
}

void AgentToolsTest::fileToolsRejectSensitiveAndSymlinks() {
    QTemporaryDir workspace;
    QTemporaryDir outside;
    QTemporaryDir state;
    QVERIFY(workspace.isValid() && outside.isValid() && state.isValid());
    const auto context = contextFor(workspace.path(), state.path());
    QVERIFY(writeFile(workspace.filePath(".env"), "SECRETO=1\n"));
    QVERIFY(writeFile(workspace.filePath(".git/config"), "secret\n"));
    QVERIFY(writeFile(workspace.filePath("ok.txt"), "hola\n"));
    QVERIFY(QFile::link(outside.path(), workspace.filePath("enlace")));
    QVERIFY(QFile::link(workspace.filePath("ok.txt"), workspace.filePath("alias.txt")));

    QVERIFY(!AgentTools::execute("fs.read", args({{"path", ".env"}}), context).ok);
    QVERIFY(!AgentTools::execute("fs.read", args({{"path", ".git/config"}}), context).ok);
    QVERIFY(!AgentTools::execute("fs.read", args({{"path", "enlace/secreto"}}), context).ok);
    QVERIFY(!AgentTools::execute("fs.read", args({{"path", "alias.txt"}}), context).ok);
    QVERIFY(!AgentTools::execute("fs.write", args({{"path", "alias.txt"}, {"content", "x"}}), context).ok);
    QVERIFY(!AgentTools::execute("fs.delete", args({{"path", "alias.txt"}}), context).ok);
    QVERIFY(!AgentTools::execute("fs.delete", args({{"path", "enlace"}}), context).ok);
    QVERIFY(writeFile(outside.filePath("secreto.txt"), "fuera\n"));
    QVERIFY(!AgentTools::execute("fs.delete", args({{"path", "../secreto.txt"}}), context).ok);
    QVERIFY(QFile::exists(outside.filePath("secreto.txt")));
}

void AgentToolsTest::permissionsDenyDangerousToolsByDefault() {
    QTemporaryDir workspace;
    QTemporaryDir state;
    QVERIFY(workspace.isValid() && state.isValid());
    QVERIFY(writeFile(workspace.filePath("notas.txt"), "original\n"));
    const auto context = contextFor(workspace.path(), state.path(), AgentTools::Permissions{});
    QVERIFY(AgentTools::execute("fs.read", args({{"path", "notas.txt"}}), context).ok);
    QVERIFY(!AgentTools::execute("fs.edit", args({{"path", "notas.txt"}, {"old", "original"}, {"new", "cambiado"}}), context).ok);
    QVERIFY(!AgentTools::execute("fs.write", args({{"path", "notas.txt"}, {"content", "cambiado"}}), context).ok);
    QVERIFY(!AgentTools::execute("fs.delete", args({{"path", "notas.txt"}}), context).ok);
    QVERIFY(!AgentTools::execute("shell.run", args({{"command", "printf hola"}}), context).ok);
    QVERIFY(!AgentTools::execute("web.fetch", args({{"url", "https://example.com"}}), context).ok);
    QVERIFY(!AgentTools::execute("host.datetime", QJsonObject{}, context).ok);
    QVERIFY(!AgentTools::execute("sandbox.run", args({{"code", "print(1)"}}), context).ok);
    QVERIFY(!AgentTools::execute("mcp.list", QJsonObject{}, context).ok);
    QCOMPARE(readFile(workspace.filePath("notas.txt")), QString("original\n"));
    QVERIFY(QFile::exists(workspace.filePath("notas.txt")));
}

void AgentToolsTest::shellTestsAndGit() {
    QTemporaryDir workspace;
    QTemporaryDir state;
    QVERIFY(workspace.isValid() && state.isValid());
    const auto context = contextFor(workspace.path(), state.path());

    auto result = AgentTools::execute("shell.run", args({{"command", "printf hola"}}), context);
    QVERIFY2(result.ok, qPrintable(result.text));
    QVERIFY(result.text.contains("hola"));
    result = AgentTools::execute("shell.run", args({{"command", "printf hola | cat"}}), context);
    QVERIFY(!result.ok);

    QVERIFY(writeFile(workspace.filePath("prueba.txt"), "contenido\n"));
    QProcess git;
    git.setWorkingDirectory(workspace.path());
    git.start("git", {"init", "-q"});
    QVERIFY(git.waitForFinished(5000));
    QCOMPARE(git.exitCode(), 0);
    git.start("git", {"config", "user.email", "test@example.com"});
    QVERIFY(git.waitForFinished(5000));
    git.start("git", {"config", "user.name", "Test"});
    QVERIFY(git.waitForFinished(5000));

    result = AgentTools::execute("git.status", QJsonObject{}, context);
    QVERIFY2(result.ok, qPrintable(result.text));
    QVERIFY(result.text.contains("prueba.txt"));
    result = AgentTools::execute("git.add", args({{"all", true}}), context);
    QVERIFY2(result.ok, qPrintable(result.text));
    result = AgentTools::execute("git.commit", args({{"message", "primer commit"}}), context);
    QVERIFY2(result.ok, qPrintable(result.text));
    result = AgentTools::execute("git.log", args({{"limit", 3}}), context);
    QVERIFY2(result.ok, qPrintable(result.text));
    QVERIFY(result.text.contains("primer commit"));
    result = AgentTools::execute("git.branch", QJsonObject{}, context);
    QVERIFY2(result.ok, qPrintable(result.text));
    result = AgentTools::execute("git.diff", QJsonObject{}, context);
    QVERIFY2(result.ok, qPrintable(result.text));

    QVERIFY(writeFile(workspace.filePath("tests/test_ok.py"),
                      "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(1, 1)\n"));
    result = AgentTools::execute("project.tests", QJsonObject{}, context);
    QVERIFY2(result.ok, qPrintable(result.text));
    QVERIFY(result.text.contains("OK"));
    result = AgentTools::execute("run_build", QJsonObject{}, context);
    QVERIFY(!result.ok);
}

void AgentToolsTest::hostTools() {
    QTemporaryDir workspace;
    QTemporaryDir state;
    QVERIFY(workspace.isValid() && state.isValid());
    const auto context = contextFor(workspace.path(), state.path());
    const QStringList tools{"host.datetime", "host.memory", "host.disk", "host.cpu",
                            "host.network", "host.system", "host.temperature"};
    for (const auto &name : tools) {
        const auto result = AgentTools::execute(name, QJsonObject{}, context);
        QVERIFY2(result.ok, qPrintable(name + ": " + result.text));
        QVERIFY(!result.text.trimmed().isEmpty());
    }
}

void AgentToolsTest::sandboxAndPersistentTodo() {
    QTemporaryDir workspace;
    QTemporaryDir state;
    QVERIFY(workspace.isValid() && state.isValid());
    const auto context = contextFor(workspace.path(), state.path());
    const auto sandbox = AgentTools::execute("sandbox.run", args({{"code", "print(6 * 7)"}}), context);
    if (!sandbox.ok && (sandbox.text.contains("bubblewrap", Qt::CaseInsensitive) ||
                        sandbox.text.contains("sandbox no está disponible", Qt::CaseInsensitive))) {
        qInfo() << "sandbox omitido:" << sandbox.text;
    } else {
        QVERIFY2(sandbox.ok, qPrintable(sandbox.text));
        QVERIFY(sandbox.text.contains("42"));
    }
    auto result = AgentTools::execute("todo.write", args({{"items", QJsonArray{"uno", "dos"}}}), context);
    QVERIFY2(result.ok, qPrintable(result.text));
    result = AgentTools::execute("todo.read", QJsonObject{}, context);
    QVERIFY2(result.ok, qPrintable(result.text));
    QVERIFY(result.text.contains("1. uno"));
    QVERIFY(result.text.contains("2. dos"));
    const auto second = contextFor(workspace.path(), state.path());
    result = AgentTools::execute("todo.read", QJsonObject{}, second);
    QVERIFY(result.text.contains("dos"));
    QVERIFY(QFile::exists(QDir(state.path()).filePath("todos.json")));
    QVERIFY(!AgentTools::execute("todo.write", args({{"items", QJsonArray{1, 2}}}), context).ok);
}

void AgentToolsTest::mcpStdioServer() {
    QTemporaryDir workspace;
    QTemporaryDir state;
    QTemporaryDir scripts;
    QVERIFY(workspace.isValid() && state.isValid() && scripts.isValid());
    const auto serverPath = scripts.filePath("mcp_fake.py");
    QVERIFY(writeFile(serverPath, R"PY(#!/usr/bin/env python3
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    method = msg.get("method")
    if method == "initialize":
        result = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "fake"}}
    elif method == "tools/list":
        result = {"tools": [{"name": "echo", "inputSchema": {"type": "object"}}]}
    elif method == "tools/call":
        text = msg["params"]["arguments"].get("text", "")
        result = {"content": [{"type": "text", "text": "eco:" + text}]}
    elif method == "resources/list":
        result = {"resources": [{"uri": "file:///demo", "name": "demo"}]}
    elif method == "resources/read":
        result = {"contents": [{"uri": "file:///demo", "text": "contenido"}]}
    elif method == "prompts/list":
        result = {"prompts": [{"name": "saludo"}]}
    elif method == "prompts/get":
        result = {"messages": [{"role": "user", "content": {"type": "text", "text": "hola"}}]}
    else:
        result = {}
    print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}), flush=True)
)PY"));
    auto context = contextFor(workspace.path(), state.path());
    context.mcpServer = "python3 " + serverPath;
    auto result = AgentTools::execute("mcp.list", args({{"kind", "tools"}}), context);
    QVERIFY2(result.ok, qPrintable(result.text));
    QVERIFY(result.text.contains("echo"));
    result = AgentTools::execute("mcp.call", args({{"tool", "echo"}, {"args_json", "{\"text\":\"hola\"}"}}), context);
    QVERIFY2(result.ok, qPrintable(result.text));
    QVERIFY(result.text.contains("eco:hola"));
    result = AgentTools::execute("mcp.read_resource", args({{"uri", "file:///demo"}}), context);
    QVERIFY2(result.ok, qPrintable(result.text));
    QVERIFY(result.text.contains("contenido"));
    result = AgentTools::execute("mcp.get_prompt", args({{"name", "saludo"}}), context);
    QVERIFY2(result.ok, qPrintable(result.text));
    QVERIFY(result.text.contains("hola"));

    context.mcpServer.clear();
    result = AgentTools::execute("mcp.list", QJsonObject{}, context);
    QVERIFY(!result.ok);
    context.permissions.mcp = false;
    context.mcpServer = "python3 " + serverPath;
    result = AgentTools::execute("mcp.call", args({{"tool", "echo"}, {"args_json", "{}"}}), context);
    QVERIFY(!result.ok);
}

void AgentToolsTest::networkFetchAndDownload() {
    QTemporaryDir workspace;
    QTemporaryDir state;
    QTemporaryDir scripts;
    QVERIFY(workspace.isValid() && state.isValid() && scripts.isValid());
    if (QStandardPaths::findExecutable("curl").isEmpty()) QSKIP("curl no está instalado");
    const auto serverPath = scripts.filePath("http_fake.py");
    QVERIFY(writeFile(serverPath, R"PY(#!/usr/bin/env python3
import http.server, socketserver, sys
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"<html><body><h1>hola mundo</h1><script>oculto</script></body></html>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *args):
        pass
server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
print(server.server_address[1], flush=True)
server.serve_forever()
)PY"));
    QProcess server;
    server.start("python3", {serverPath});
    QVERIFY(server.waitForStarted(3000));
    QByteArray line;
    QElapsedTimer timer;
    timer.start();
    while (!line.contains('\n') && timer.elapsed() < 5000) {
        server.waitForReadyRead(100);
        line += server.readAllStandardOutput();
    }
    const int port = line.trimmed().toInt();
    QVERIFY2(port > 0, qPrintable(QString::fromUtf8(line)));
    const auto url = QString("http://127.0.0.1:%1/pagina.html").arg(port);

    const auto context = contextFor(workspace.path(), state.path());
    auto result = AgentTools::execute("web.fetch", args({{"url", url}}), context);
    QVERIFY2(result.ok, qPrintable(result.text));
    QVERIFY(result.text.contains("hola mundo"));
    QVERIFY(!result.text.contains("oculto"));

    result = AgentTools::execute("web.download", args({{"url", url}, {"filename", "pagina.html"}}), context);
    QVERIFY2(result.ok, qPrintable(result.text));
    const auto downloaded = QDir(workspace.path()).filePath("descargas/pagina.html");
    QVERIFY(QFile::exists(downloaded));
    QVERIFY(readFile(downloaded).contains("hola mundo"));
    QVERIFY(!AgentTools::execute("web.fetch", args({{"url", "ftp://example.com/x"}}), context).ok);

    server.kill();
    server.waitForFinished(2000);
}

QTEST_GUILESS_MAIN(AgentToolsTest)
#include "agent_tools_test.moc"
