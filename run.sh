#!/usr/bin/env bash
# macOS / Linux launcher. Double-click or run:  ./run.sh
set -e
cd "$(dirname "$0")"

# find a python 3
if command -v python3 >/dev/null 2>&1; then PY=python3
elif command -v python >/dev/null 2>&1; then PY=python
else echo "Python 3 not found. Install it from https://python.org and retry."; exit 1
fi

"$PY" setup.py "$@"
