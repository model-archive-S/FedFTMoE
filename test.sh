#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${script_dir}"
# Pass the complete checkpoint explicitly; all test.py options are supported.
exec "${PYTHON:-python}" test.py "$@"
