#!/bin/bash
# Visible split: score every submission on disk.
#
#   bash scripts/evaluate_train.sh       (no arguments)
#
# Every outputs/<name>/predict.sh is run on the visible-split inputs built from
# the public generator; writes scoring/scores_train.json from scratch.

set -e
cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
mkdir -p scoring
python eval/train/evaluate.py --outputs-dir "${OUTPUTS_DIR:-outputs}" --scores "${TRAIN_SCORES_PATH:-scoring/scores_train.json}"
