#pragma once

#include <string>
#include <vector>

namespace ih {

// Options resolved from `ihengine download`. Exactly one source is required:
// a catalog alias, a direct URL, or a Hugging Face repository + file pair.
struct ModelDownloadOptions {
    std::string alias;
    std::string url;
    std::string repo;
    std::string file;
    std::string revision = "main";
    std::string output_dir;
    std::string name;
    std::string sha256;
    bool force = false;
    bool verify_gguf = true;
    bool json = false;
    bool quiet = false;
    // Print only the final model path (used by scripts such as quickstart.sh).
    bool print_path = false;
};

// One entry of the curated catalog. The catalog is the source of truth for the
// `download` command and for `download --list`.
struct CatalogEntry {
    std::string alias;
    std::string repo;
    std::string file;
    std::string sha256;
    std::string size;
    std::string description;
};

// Returns the curated catalog in display order.
std::vector<CatalogEntry> model_catalog_entries();

// Pure helpers, exposed so they can be tested without network access.
std::string huggingface_url(const std::string & repo, const std::string & revision,
                            const std::string & file);
std::string url_basename(const std::string & url);
std::string model_directory_from(const std::string & ih_model_dir,
                                 const std::string & xdg_data_home,
                                 const std::string & home);

// Downloads one GGUF into the model directory and returns a process exit code.
int run_model_download(const ModelDownloadOptions & options);

// Writes the curated model catalog in Spanish. With `json` it emits a
// deterministic JSON array instead of the human-readable table.
void print_model_catalog(bool json = false);

// Returns the default model directory:
//   $IH_MODEL_DIR, $XDG_DATA_HOME/ihengine/models or ~/.local/share/ihengine/models.
std::string default_model_directory();

} // namespace ih
