#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
uv venv --python 3.10 --allow-existing /home/ray/.local/share/racecar-training/venv
uv pip install --python /home/ray/.local/share/racecar-training/venv/bin/python -r requirements-tested.lock
