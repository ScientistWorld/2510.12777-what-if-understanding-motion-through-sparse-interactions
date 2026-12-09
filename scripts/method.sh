#!/bin/bash
# Train the paper's method (scaled Flow Poke Transformer) and install it as a
# benchmark submission: outputs/fpt_reference/{checkpoint.pt,predict.sh}.
#
# Usage: bash scripts/method.sh [extra train.py flags]
# Environment: OUTPUT_DIR (default outputs/fpt_reference), SEED (default 0).

set -e
cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/fpt_reference}"
mkdir -p "$OUTPUT_DIR"
python method/fpt_reproduction/train.py --out-dir "$OUTPUT_DIR" --seed "${SEED:-0}" "$@" 2>&1 | tee "$OUTPUT_DIR/train.log"
