#!/usr/bin/env bash
# In a Colab cell:  !bash scripts/run_colab.sh "/content/drive/MyDrive/.../VisA_20220922.zip"
set -euo pipefail
cd "$(dirname "$0")/.."
pip install -q -r requirements.txt
python -m pcb_ae all --config "${2:-configs/pcb1_192.json}" --data-source drive --drive-archive "$1" --download-zip
