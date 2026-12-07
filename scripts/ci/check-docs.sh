#!/usr/bin/env bash
# Static documentation checks: required files, local links, secrets,
# workflows, SDD evidence and packaging syntax.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

python3 "$ROOT/scripts/ci/check_docs.py" "$ROOT"
