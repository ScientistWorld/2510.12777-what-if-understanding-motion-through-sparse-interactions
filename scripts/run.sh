#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

# Regenerate prediction artifacts with the active upstream-FPT wrapper and the
# nested paper-style training objective, then refresh all score files.
rm -rf outputs/baseline_nearest outputs/baseline_large_motion outputs/fpt_synthetic outputs/fpt_large_motion
rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json
rm -f scoring/eval_train_runs.json scoring/eval_test_runs.json

FPT_STEPS="${FPT_STEPS:-2000}" \
FPT_BATCH_SIZE="${FPT_BATCH_SIZE:-48}" \
FPT_TRAIN_N="${FPT_TRAIN_N:-30000}" \
FPT_EVAL_N="${FPT_EVAL_N:-512}" \
  bash scripts/reproduce.sh

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
