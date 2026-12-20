#!/usr/bin/env bash
# Usage: scripts/run_local.sh /path/to/VisA_20220922.zip [config.json]
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pcb_ae all --config "${2:-configs/pcb1_192.json}" --data-source local --local-path "$1"
