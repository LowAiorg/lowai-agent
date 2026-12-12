#include "model_download.hpp"

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "errors.hpp"
#include "json.hpp"
#include "sha256.hpp"
#include "util.hpp"

namespace ih {
namespace {

constexpr const char * kDownloaderVersion = "0.11.0";

struct CatalogModel {
    const char * alias;
    const char * repo;
    const char * file;
    const char * sha256;
    const char * size;
    const char * description;
};

// Only models exercised by the engine are listed. The generic --repo/--file
// path accepts any other GGUF published on Hugging Face. The hashes are the
// LFS oids published by the repositories; they are verified automatically.
constexpr CatalogModel kCatalog[] = {
    {"smollm2-135m", "bartowski/SmolLM2-135M-Instruct-GGUF",
     "SmolLM2-135M-Instruct-Q8_0.gguf",
     "5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83", "~145 MB",
     "el más rápido para comprobar que todo funciona"},
    {"qwen3-0.6b", "unsloth/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q4_K_M.gguf",
     "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a", "~0,4 GB",
     "Qwen3 pequeño, útil para pruebas de agente"},
    {"llama-3.2-1b", "bartowski/Llama-3.2-1B-Instruct-GGUF",
     "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
     "6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83", "~0,8 GB",
     "denso 1B validado en CPU y OpenCL"},
    {"qwen2.5-3b", "bartowski/Qwen2.5-3B-Instruct-GGUF",
     "Qwen2.5-3B-Instruct-Q4_K_M.gguf",
     "9c9f56a391a3abbd5b89d0245bf6106081bcc3173119d4229235dd9d23253f94", "~1,9 GB",
     "el recomendado para chat y herramientas en la UHD 620"},
    {"qwen2.5-7b", "bartowski/Qwen2.5-7B-Instruct-GGUF",
     "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
     "65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423", "~4,7 GB",
     "7B cuantizado para CPU con 15 GB de RAM"},
    {"llama-3.1-8b", "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
     "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
     "7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c", "~4,9 GB",
     "8B validado; requiere CPU cuantizada o GPU con memoria"},
};

std::string lower_ascii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char character) {
        return static_cast<char>(std::tolower(character));
    });
    return value;
}

const size_t kCatalogSize = sizeof(kCatalog) / sizeof(kCatalog[0]);

const CatalogModel * find_catalog_model(const std::string & alias) {
    const std::string wanted = lower_ascii(alias);
    for (const CatalogModel & model : kCatalog) {
        if (wanted == model.alias) return &model;
    }
    return nullptr;
}

bool is_http_url(const std::string & value) {
    return starts_with(value, "http://") || starts_with(value, "https://");
}

std::string basename_from_url(const std::string & url) {
    const size_t query = url.find_first_of("?#");
    const std::string clean = query == std::string::npos ? url : url.substr(0, query);
    const size_t slash = clean.find_last_of('/');
    return slash == std::string::npos ? clean : clean.substr(slash + 1);
}

std::string human_size(uint64_t bytes) {
    static const char * units[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    double value = static_cast<double>(bytes);
    size_t unit = 0;
    while (value >= 1024.0 && unit + 1 < sizeof(units) / sizeof(units[0])) {
        value /= 1024.0;
        ++unit;
    }
    std::ostringstream out;
    out << std::fixed << std::setprecision(unit == 0 ? 0 : 1) << value << ' ' << units[unit];
    return out.str();
}

uint64_t file_size_bytes(const std::string & path) {
    struct stat info {};
    if (::stat(path.c_str(), &info) != 0 || !S_ISREG(info.st_mode)) return 0;
    return static_cast<uint64_t>(info.st_size);
}

bool has_gguf_magic(const std::string & path) {
    std::ifstream input(path, std::ios::binary);
    char magic[4] = {};
    if (!input.read(magic, 4)) return false;
    return std::memcmp(magic, "GGUF", 4) == 0;
}

std::string find_in_path(const std::string & program) {
    if (program.empty()) return {};
    if (program.find('/') != std::string::npos) {
        return ::access(program.c_str(), X_OK) == 0 ? program : std::string();
    }
    const char * path = std::getenv("PATH");
    if (path == nullptr) return {};
    for (const std::string & directory : split(path, ':')) {
        if (directory.empty()) continue;
        const std::string candidate = directory + "/" + program;
        if (::access(candidate.c_str(), X_OK) == 0) return candidate;
    }
    return {};
}

int spawn_and_wait(const std::vector<std::string> & arguments) {
    if (arguments.empty()) return 127;
    std::vector<char *> argv;
    argv.reserve(arguments.size() + 1);
    for (const std::string & argument : arguments) {
        argv.push_back(const_cast<char *>(argument.c_str()));
    }
    argv.push_back(nullptr);

    const pid_t pid = ::fork();
    if (pid < 0) {
        throw Error("no se pudo iniciar el descargador: " + std::string(std::strerror(errno)),
                    ExitCode::failure, "process");
    }
    if (pid == 0) {
        ::execvp(argv[0], argv.data());
        std::fprintf(stderr, "error: no se pudo ejecutar %s: %s\n", argv[0],
                     std::strerror(errno));
        ::_exit(127);
    }
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
    return 1;
}

bool stderr_is_tty() {
    return ::isatty(STDERR_FILENO) == 1;
}

int download_with_curl(const std::string & curl, const std::string & url,
                       const std::string & part, bool resume, bool quiet) {
    std::vector<std::string> command = {
        curl,
        "--fail",
        "--location",
        "--retry", "5",
        "--retry-delay", "2",
        "--connect-timeout", "20",
        "--user-agent", std::string("ihengine/") + kDownloaderVersion,
        "--output", part,
    };
    if (resume) command.push_back("--continue-at");
    if (resume) command.push_back("-");
    if (quiet || !stderr_is_tty()) {
        command.push_back("--silent");
        command.push_back("--show-error");
    } else {
        command.push_back("--progress-bar");
    }
    command.push_back(url);
    return spawn_and_wait(command);
}

int download_with_wget(const std::string & wget, const std::string & url,
                       const std::string & part, bool resume, bool quiet) {
    std::vector<std::string> command = {
        wget,
        resume ? "--continue" : "--no-continue",
        "--tries=5",
        "--timeout=30",
        "--user-agent=ihengine/" + std::string(kDownloaderVersion),
        "--output-document=" + part,
    };
    if (quiet) command.push_back("--quiet");
    else if (!stderr_is_tty()) command.push_back("--no-verbose");
    command.push_back(url);
    return spawn_and_wait(command);
}

void print_catalog_header() {
    std::cout << "Modelos recomendados para ihengine (GGUF)\n\n";
    std::cout << "  " << std::left << std::setw(16) << "NOMBRE" << std::setw(10) << "TAMAÑO"
              << "DESCRIPCIÓN\n";
    std::cout << "  " << std::string(74, '-') << "\n";
    for (const CatalogModel & model : kCatalog) {
        std::cout << "  " << std::left << std::setw(16) << model.alias << std::setw(10)
                  << model.size << model.description << "\n";
    }
    std::cout << "\nUso:\n"
                 "  ihengine download <nombre>\n"
                 "  ihengine download --list\n"
                 "  ihengine download --repo ORG/REPO --file ARCHIVO.gguf\n"
                 "  ihengine download --url https://.../archivo.gguf\n\n"
                 "El destino por defecto es " << default_model_directory() << "\n";
}

} // namespace

std::vector<CatalogEntry> model_catalog_entries() {
    std::vector<CatalogEntry> entries;
    entries.reserve(kCatalogSize);
    for (const CatalogModel & model : kCatalog) {
        entries.push_back({model.alias, model.repo, model.file, model.sha256, model.size,
                           model.description});
    }
    return entries;
}

std::string huggingface_url(const std::string & repo, const std::string & revision,
                            const std::string & file) {
    auto trim_slash = [](std::string value) {
        while (!value.empty() && value.front() == '/') value.erase(value.begin());
        while (!value.empty() && value.back() == '/') value.pop_back();
        return value;
    };
    return "https://huggingface.co/" + trim_slash(repo) + "/resolve/" +
           trim_slash(revision) + "/" + trim_slash(file);
}

std::string url_basename(const std::string & url) {
    return basename_from_url(url);
}

std::string model_directory_from(const std::string & ih_model_dir,
                                 const std::string & xdg_data_home,
                                 const std::string & home) {
    if (!ih_model_dir.empty()) return home_expand(ih_model_dir);
    if (!xdg_data_home.empty()) return xdg_data_home + "/ihengine/models";
    if (!home.empty()) return home + "/.local/share/ihengine/models";
    return "models";
}

std::string default_model_directory() {
    const auto env_or_empty = [](const char * name) {
        const char * value = std::getenv(name);
        return value == nullptr ? std::string() : std::string(value);
    };
    return model_directory_from(env_or_empty("IH_MODEL_DIR"), env_or_empty("XDG_DATA_HOME"),
                                env_or_empty("HOME"));
}

void print_model_catalog(bool json) {
    if (!json) {
        print_catalog_header();
        return;
    }
    Json catalog = Json::array();
    for (const CatalogEntry & model : model_catalog_entries()) {
        Json entry = Json::object();
        entry["alias"] = model.alias;
        entry["repo"] = model.repo;
        entry["file"] = model.file;
        entry["sha256"] = model.sha256;
        entry["size"] = model.size;
        entry["description"] = model.description;
        entry["url"] = huggingface_url(model.repo, "main", model.file);
        catalog.push_back(entry);
    }
    std::cout << catalog.dump() << "\n";
}

int run_model_download(const ModelDownloadOptions & input) {
    ModelDownloadOptions options = input;
    std::string url;
    std::string suggested_name;
    std::string expected_sha256 = options.sha256;

    if (!options.alias.empty()) {
        const CatalogModel * model = find_catalog_model(options.alias);
        if (model == nullptr) {
            throw UsageError("modelo '" + options.alias +
                             "' no está en el catálogo; usa `ihengine download --list` o "
                             "--repo/--file para indicar otro GGUF");
        }
        url = huggingface_url(model->repo, options.revision, model->file);
        suggested_name = model->file;
        if (expected_sha256.empty() && options.verify_gguf) expected_sha256 = model->sha256;
    } else if (!options.url.empty()) {
        if (!is_http_url(options.url)) {
            throw UsageError("--url debe empezar por http:// o https://");
        }
        url = options.url;
        suggested_name = basename_from_url(options.url);
    } else {
        if (!options.repo.empty() && !options.file.empty()) {
            url = huggingface_url(options.repo, options.revision, options.file);
            suggested_name = options.file;
        } else {
            throw UsageError(
                "indica un modelo del catálogo, --repo/--file o --url; "
                "ejemplo: ihengine download smollm2-135m");
        }
    }

    std::string name = options.name.empty() ? suggested_name : options.name;
    name = basename_of(name);
    if (name.empty() || name == "." || name == "/") {
        throw UsageError("no se pudo deducir el nombre del archivo; usa --name ARCHIVO.gguf");
    }
    const std::string directory =
        options.output_dir.empty() ? default_model_directory() : home_expand(options.output_dir);
    make_directories(directory);
    if (!is_directory(directory)) {
        throw Error("no se pudo crear el directorio de modelos: " + directory,
                    ExitCode::failure, "io");
    }

    const std::string destination = directory + "/" + name;
    const std::string part = destination + ".part";

    if (!options.force && file_exists(destination)) {
        const uint64_t size = file_size_bytes(destination);
        if (options.print_path && !options.json) {
            std::cout << destination << "\n";
        } else if (!options.quiet && !options.json) {
            std::cout << "El modelo ya existe: " << destination << " (" << human_size(size)
                      << ")\n";
            std::cout << "Usa --force para descargarlo de nuevo.\n";
        }
        if (options.json) {
            Json result = Json::object();
            result["path"] = destination;
            result["bytes"] = size;
            result["downloaded"] = false;
            std::cout << result.dump() << "\n";
        }
        return static_cast<int>(ExitCode::ok);
    }

    if (!options.quiet && !options.json && !options.print_path) {
        std::cout << "Descargando modelo\n"
                  << "  origen: " << url << "\n"
                  << "  destino: " << destination << "\n";
    }

    const std::string curl = find_in_path("curl");
    const std::string wget = curl.empty() ? find_in_path("wget") : std::string();
    if (curl.empty() && wget.empty()) {
        throw Error(
            "no se encontró curl ni wget. Instala uno con `sudo apt install curl` "
            "o descarga el archivo manualmente y usa --model.",
            ExitCode::unavailable, "downloader");
    }

    bool resume = !options.force && file_exists(part) && file_size_bytes(part) > 0;
    if (options.force) std::remove(part.c_str());

    const bool quiet_transfer = options.quiet || options.json || options.print_path;
    int code = 0;
    if (!curl.empty()) {
        code = download_with_curl(curl, url, part, resume, quiet_transfer);
        // Some mirrors reject Range on a fresh request. Retry from zero once.
        if (code == 33 && resume) {
            std::remove(part.c_str());
            resume = false;
            code = download_with_curl(curl, url, part, false, quiet_transfer);
        }
    } else {
        code = download_with_wget(wget, url, part, resume, quiet_transfer);
    }

    if (code != 0) {
        throw Error("la descarga falló (código " + std::to_string(code) +
                        "). Se conserva " + part + " para reanudarla con el mismo comando.",
                    ExitCode::failure, "download");
    }
    if (!file_exists(part) || file_size_bytes(part) == 0) {
        throw Error("la descarga terminó pero el archivo está vacío: " + part,
                    ExitCode::failure, "download");
    }
    if (options.verify_gguf && !has_gguf_magic(part)) {
        throw Error("el archivo descargado no tiene cabecera GGUF; se conserva en " + part,
                    ExitCode::failure, "download");
    }

    std::string digest;
    if (!expected_sha256.empty()) {
        if (!options.quiet && !options.json && !options.print_path) {
            std::cout << "Verificando SHA-256…\n";
        }
        digest = sha256_file_hex(part);
        if (lower_ascii(digest) != lower_ascii(expected_sha256)) {
            throw Error("SHA-256 no coincide. Esperado: " + expected_sha256 +
                            "; obtenido: " + digest + " (archivo: " + part + ")",
                        ExitCode::failure, "download");
        }
    }

    if (std::rename(part.c_str(), destination.c_str()) != 0) {
        throw Error("no se pudo mover la descarga a " + destination + ": " +
                        std::strerror(errno),
                    ExitCode::failure, "io");
    }
    const uint64_t size = file_size_bytes(destination);
    if (digest.empty()) digest = sha256_file_hex(destination);

    if (options.json) {
        Json result = Json::object();
        result["path"] = destination;
        result["url"] = url;
        result["bytes"] = size;
        result["sha256"] = digest;
        result["downloaded"] = true;
        std::cout << result.dump() << "\n";
        return static_cast<int>(ExitCode::ok);
    }

    if (options.print_path) {
        std::cout << destination << "\n";
        return static_cast<int>(ExitCode::ok);
    }

    if (!options.quiet && !options.json) {
        std::cout << "\nModelo listo\n"
                  << "  archivo: " << destination << "\n"
                  << "  tamaño:  " << human_size(size) << "\n"
                  << "  sha256:  " << digest << "\n\n"
                  << "Siguiente paso:\n"
                  << "  ihengine validate --model \"" << destination << "\"\n"
                  << "  ihengine chat --model \"" << destination
                  << "\" --backend opencl_gen9\n";
        if (size > 3ULL * 1024ULL * 1024ULL * 1024ULL) {
            std::cout << "\nSi no cabe en la GPU, usa la CPU cuantizada:\n"
                      << "  ihengine run --model \"" << destination
                      << "\" --backend cpu --cpu-quantized --prompt \"Hola\"\n";
        }
    }
    return static_cast<int>(ExitCode::ok);
}

} // namespace ih
