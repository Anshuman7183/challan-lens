#!/bin/sh
cd "$(dirname "$0")" || exit 1
[ -d venv ] || { python3 -m venv venv && venv/bin/pip install -q -r requirements.txt; } || exit 1
venv/bin/python scripts/get_models.py || exit 1
exec venv/bin/python -m tvd.server
