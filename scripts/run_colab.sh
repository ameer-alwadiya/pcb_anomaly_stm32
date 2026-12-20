#!/usr/bin/env bash
# In a Colab cell (mount Drive in a notebook cell first: drive.mount('/content/drive')):
#   !bash scripts/run_colab.sh "/content/drive/MyDrive/.../VisA_20220922.zip" [config.json]
set -euo pipefail
cd "$(dirname "$0")/.."
pip install -q -r requirements.txt
python -m pcb_ae all --config "${2:-configs/pcb1_192.json}" --data-source local --local-path "$1" --download-zip
