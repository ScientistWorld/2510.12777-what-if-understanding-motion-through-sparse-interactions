#!/bin/bash
# Standard evaluation on the visible split: scores every outputs/<name>/predict.sh
# submission and writes scoring/scores.json. Uses only eval/ and data/; never method/.
#
# A submission is a directory outputs/<name>/ with an executable predict.sh:
#   predict.sh <inputs.pt> <outputs.pt>
# See eval/train/evaluate.py for the input/output tensor contract.
#
# Usage: bash scripts/evaluate.sh

set -e
cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
mkdir -p scoring
python eval/train/evaluate.py --outputs-dir "${OUTPUTS_DIR:-outputs}" --scores scoring/scores.json
