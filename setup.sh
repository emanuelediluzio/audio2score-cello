#!/bin/bash
# Install on macOS (Apple Silicon): bash setup.sh [--orchset]
set -e; cd "$(dirname "$0")"; export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH
[ -d ext/SheetSage2-Refined ] || git clone -q https://github.com/anime-song/SheetSage2-Refined ext/SheetSage2-Refined
git -C ext/SheetSage2-Refined checkout -q edb9e7562be134aac92d1eadf5bfe868453d9386
[ -d .venv ] || uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python -r requirements.txt ./ext/SheetSage2-Refined
mkdir -p models/ss2r data out; H=https://huggingface.co/anime-song/SheetSage2-Refined/resolve/main
[ -f models/ss2r/melody-m4.safetensors ] || curl -fsSL $H/heads/melody-m4.safetensors -o models/ss2r/melody-m4.safetensors
[ -f models/ss2r/beat-v7u.safetensors ] || curl -fsSL $H/heads/beat-v7u.safetensors -o models/ss2r/beat-v7u.safetensors
[ -f models/ss2r/encoder.safetensors ] || curl -fL -C - --retry 5 $H/sheetsage2/model.safetensors -o models/ss2r/encoder.safetensors
if [ "$1" = --orchset ]; then curl -fL "https://zenodo.org/api/records/1289786/files/Orchset_dataset_0.zip/content" -o data/orchset.zip; mkdir -p data/orchset; unzip -q -n data/orchset.zip -d data/orchset; fi
echo "Ready. Start the app with ./start.command"
command -v muscriptor >/dev/null || echo "Still missing: MuScriptor. Run: uv tool install muscriptor"
command -v mscore >/dev/null || [ -d "/Applications/MuseScore 4.app" ] || echo "Optional: MuseScore 4 adds PDF export and string sounds (https://musescore.org)"
