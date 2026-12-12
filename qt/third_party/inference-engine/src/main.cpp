#include "cli.hpp"

#include <cstdio>

#include "errors.hpp"
#include "util.hpp"

int main(int argc, char ** argv) {
    try {
        return ih::run_cli(argc, argv);
    } catch (const ih::Error & error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return static_cast<int>(error.code());
    } catch (const std::exception & error) {
        std::fprintf(stderr, "internal error: %s\n", error.what());
        return static_cast<int>(ih::ExitCode::failure);
    }
}
