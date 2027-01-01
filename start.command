#!/bin/bash
# Double-click in Finder, or run: ./start.command
cd "$(dirname "$0")"; export PYTHONPATH=. PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH
[ -f models/ss2r/encoder.safetensors ] && [ -d .venv ] || bash setup.sh || exit 1
exec .venv/bin/python -m a2s.app "$@"
