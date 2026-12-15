#!/usr/bin/env bash
# Full verification suite for Genesys Desktop Agent.
#
# Runs the backend and engine suites, the Python desktop tests, the SDD
# validator (including --strict-sources and the injected-failure self-test) and
# the documentation checks. It does not download models nor touch user data.
#
# Environment:
#   LLAMA_LOCAL_LIBS      reuse prebuilt llama.cpp static libraries
#   GENESYS_DEB             also validate this .deb against the tree
#   GENESYS_DEB_INSTALLED=1 also validate the installed package in /usr
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

step() { printf '\n==> %s\n' "$*"; }

step "Backend: cargo metadata --locked"
cargo metadata --locked --format-version 1 >/dev/null

step "Backend: cargo fmt --check"
cargo fmt --all -- --check

step "Backend: cargo clippy"
cargo clippy --locked

step "Backend: cargo test"
cargo test --locked -- --test-threads=1

step "Motor: cargo fmt --check"
(cd memvid-agent-core && cargo fmt --all -- --check)

step "Motor: cargo clippy --lib"
(cd memvid-agent-core && cargo clippy --locked --lib)

step "Motor: cargo test"
(cd memvid-agent-core && cargo test --locked -- --test-threads=1)

step "Python tests"
/usr/bin/python3 -m unittest discover -s tests -v

step "SDD: check_sdd --strict-sources"
/usr/bin/python3 scripts/ci/check_sdd.py --strict-sources

step "SDD: self-test"
/usr/bin/python3 scripts/ci/check_sdd.py --self-test

if [[ "${GENESYS_DEB_INSTALLED:-0}" == "1" ]]; then
    step "SDD: paquete instalado"
    /usr/bin/python3 scripts/ci/check_deb_sdd.py --installed
fi

if [[ -n "${GENESYS_DEB:-}" ]]; then
    step "SDD: paquete .deb"
    /usr/bin/python3 scripts/ci/check_deb_sdd.py "$GENESYS_DEB"
fi

step "Documentation checks"
"$ROOT/scripts/ci/check-docs.sh"

printf '\nverify: OK\n'
