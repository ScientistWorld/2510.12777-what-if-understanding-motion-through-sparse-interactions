#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

OUTPUT_DIR="${OUTPUT_DIR:-outputs/fpt_synthetic}"
EXPERIMENT="${EXPERIMENT:-synthetic_articulated_core}"

python method/fpt_reproduction/run.py --output-dir "$OUTPUT_DIR" "$@"
bash scripts/evaluate.sh "$OUTPUT_DIR" compact_fpt "$EXPERIMENT"
