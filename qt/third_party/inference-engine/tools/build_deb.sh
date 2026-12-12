#!/bin/bash
# Build a portable amd64 .deb inside Ubuntu 20.04. The binary links ICU and
# libstdc++ statically and only needs libc6 >= 2.29, libgomp1 and an OpenCL
# loader at runtime, so the same package runs on 20.04, 22.04 and 24.04.
set -euo pipefail
ENGINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_DIR="$(cd "${ENGINE_DIR}/.." && pwd)"

docker run --rm \
  -v "${WORKSPACE_DIR}:/work" \
  -w "/work/inference engine" \
  ubuntu:20.04 bash -c '
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq dpkg-dev debhelper cmake ninja-build g++ libicu-dev \
  ocl-icd-opencl-dev opencl-headers >/tmp/apt.log 2>&1
dpkg-buildpackage -b -uc -us >/tmp/deb.log 2>&1
'

DEB="$(ls -t "${WORKSPACE_DIR}"/ihengine_*_amd64.deb | head -1)"
mkdir -p "${WORKSPACE_DIR}/dist"
cp -f "${DEB}" "${WORKSPACE_DIR}/dist/"
echo "package: ${WORKSPACE_DIR}/dist/$(basename "${DEB}")"
