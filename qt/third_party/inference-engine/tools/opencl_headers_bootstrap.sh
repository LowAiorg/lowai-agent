#!/usr/bin/env bash
# Install the latest Khronos OpenCL-Headers in an isolated prefix, without
# touching /usr/include/CL. The loader and the Intel NEO driver are separate
# components and are not modified by this script.
#
#   tools/opencl_headers_bootstrap.sh
#   OPENCL_HEADERS_UPDATE=1 tools/opencl_headers_bootstrap.sh
#
# Defaults:
#   source:  $HOME/src/OpenCL-Headers
#   prefix:  $HOME/opt/opencl-headers
#
# After install, configure a separate build tree:
#   cmake -S . -B build-opencl-headers -G Ninja \
#     -DCMAKE_BUILD_TYPE=RelWithDebInfo \
#     -DOpenCL_INCLUDE_DIR="$HOME/opt/opencl-headers/include"
#   cmake --build build-opencl-headers -j"$(nproc)"
set -euo pipefail

SOURCE="${OPENCL_HEADERS_SRC:-$HOME/src/OpenCL-Headers}"
PREFIX="${OPENCL_HEADERS_PREFIX:-$HOME/opt/opencl-headers}"
REPOSITORY="https://github.com/KhronosGroup/OpenCL-Headers.git"

if [[ ! -d "$SOURCE/.git" ]]; then
  mkdir -p "$(dirname "$SOURCE")"
  git clone --depth 1 "$REPOSITORY" "$SOURCE"
fi

if [[ "${OPENCL_HEADERS_UPDATE:-0}" == "1" ]]; then
  git -C "$SOURCE" fetch --depth 1 origin main
  git -C "$SOURCE" checkout --quiet FETCH_HEAD
fi

cmake -S "$SOURCE" -B "$SOURCE/build" -DCMAKE_INSTALL_PREFIX="$PREFIX"
cmake --build "$SOURCE/build" --target install

REVISION="$(git -C "$SOURCE" rev-parse HEAD)"
SUBJECT="$(git -C "$SOURCE" log -1 --format='%h %cs %s')"

printf 'OpenCL-Headers installed\n'
printf '  source:   %s\n' "$SOURCE"
printf '  prefix:   %s\n' "$PREFIX"
printf '  revision: %s\n' "$REVISION"
printf '  commit:   %s\n' "$SUBJECT"
printf '  cl.h:     %s\n' "$(sha256sum "$PREFIX/include/CL/cl.h" | cut -d' ' -f1)"
printf '  note:     the engine pins CL_TARGET_OPENCL_VERSION=300; the loader\n'
printf '            and the Intel NEO driver are not modified by this script.\n'
