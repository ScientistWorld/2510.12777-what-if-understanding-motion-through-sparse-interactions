#!/bin/bash
# Score the held-out test slice of the same method entries scored on train.
#
# Argument contract mirrors scripts/evaluate.sh:
#   bash scripts/evaluate_test.sh <run_dir> [method_name] [experiment]
#
# With no arguments, the script reads scoring/scores_train.json plus the train
# run manifest and scores every method entry found there. It writes only
# scoring/scores_test.json and invokes eval/test/.

set -e

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"

mkdir -p scoring

SCORES_PATH="${SCORES_PATH:-scoring/scores_test.json}"
TRAIN_SCORES_PATH="${TRAIN_SCORES_PATH:-scoring/scores_train.json}"
TRAIN_MANIFEST_PATH="${TRAIN_RUNS_MANIFEST:-scoring/eval_train_runs.json}"
MANIFEST_PATH="${TEST_RUNS_MANIFEST:-scoring/eval_test_runs.json}"

if [ "$#" -gt 0 ]; then
  ARGS=(--run-dir "$1" --scores "$SCORES_PATH" --manifest "$MANIFEST_PATH")
  if [ "$#" -gt 1 ] && [ -n "$2" ]; then
    ARGS+=(--method-name "$2")
  fi
  if [ "$#" -gt 2 ] && [ -n "$3" ]; then
    ARGS+=(--experiment "$3")
  fi
  python eval/test/evaluate.py "${ARGS[@]}"
else
  python eval/test/evaluate.py \
    --discover-dir outputs \
    --scores "$SCORES_PATH" \
    --train-scores "$TRAIN_SCORES_PATH" \
    --train-manifest "$TRAIN_MANIFEST_PATH" \
    --manifest "$MANIFEST_PATH"
fi
