#!/usr/bin/env bash
# Compatibility entry point for source checkouts. The CLI lives in run_shell.py.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
exec "${PYTHON:-python3}" "$HERE/run_shell.py" "$@"
