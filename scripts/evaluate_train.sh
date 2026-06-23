#!/bin/bash
# Score the visible train slice of saved prediction artifacts.
#
# Argument contract mirrors scripts/evaluate.sh:
#   bash scripts/evaluate_train.sh <run_dir> [method_name] [experiment]
#
# With no arguments, all outputs/*/predictions.pt artifacts are discovered and
# scored. No method name is hardcoded; names are inferred from metadata or the
# artifact directory.

set -e

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"

mkdir -p scoring

SCORES_PATH="${SCORES_PATH:-scoring/scores_train.json}"
MANIFEST_PATH="${TRAIN_RUNS_MANIFEST:-scoring/eval_train_runs.json}"

if [ "$#" -gt 0 ]; then
  ARGS=(--run-dir "$1" --scores "$SCORES_PATH" --manifest "$MANIFEST_PATH")
  if [ "$#" -gt 1 ] && [ -n "$2" ]; then
    ARGS+=(--method-name "$2")
  fi
  if [ "$#" -gt 2 ] && [ -n "$3" ]; then
    ARGS+=(--experiment "$3")
  fi
  python eval/train/evaluate.py "${ARGS[@]}"
else
  python eval/train/evaluate.py \
    --discover-dir outputs \
    --scores "$SCORES_PATH" \
    --manifest "$MANIFEST_PATH"
fi
