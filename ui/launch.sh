#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
exec "${PYTHON:-python3}" -m uvicorn ui.server:app --host 127.0.0.1 --port "${KVOPT_PORT:-11436}"
