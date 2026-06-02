#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python method/fpt_reproduction/run.py "$@"
bash scripts/evaluate.sh outputs/fpt_synthetic compact_fpt
