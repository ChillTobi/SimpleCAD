#!/usr/bin/env bash
cd "$(dirname "$0")"
if [ ! -f ".venv/bin/python" ]; then
    echo "[error] .venv not found. Run: python build.py --venv --platform linux"
    exit 1
fi
source .venv/bin/activate
# Detached, so the shell / terminal window can close while SimpleCAD keeps running.
# Errors are written to simplecad_error.txt. To see output: python src/SimpleCAD.py
nohup python src/SimpleCAD.py </dev/null >/dev/null 2>&1 &
