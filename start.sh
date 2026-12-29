#!/bin/sh
cd "$(dirname "$0")" || exit 1
if [ ! -d venv ]; then
  PY=
  for p in python3.12 python3.13 python3.14 python3; do
    if "$p" -c 'import sys; sys.exit(not (3, 12) <= sys.version_info[:2] <= (3, 14))' 2>/dev/null; then PY=$p; break; fi
  done
  [ -n "$PY" ] || { echo "Install Python 3.12 from python.org first."; exit 1; }
  echo "First start: installing. This takes a few minutes."
  "$PY" -m venv venv || { echo "The folder venv could not be created."; rm -rf venv; exit 1; }
  venv/bin/python -m pip install -q -r requirements.txt || { echo "The installation failed. Check the internet connection."; rm -rf venv; exit 1; }
fi
venv/bin/python scripts/get_models.py || exit 1
exec venv/bin/python -m tvd.server
