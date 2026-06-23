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

# Fresh smoke reproduction: regenerate predictions with the upstream FPT
# computation path at small scale, then score through the method-agnostic eval.
rm -f scoring/scores.json
OUTPUT_DIR=outputs/baseline_nearest EXPERIMENT=synthetic_articulated_core \
  bash scripts/baseline.sh --eval-n 512 --batch-size 128 --flow-scale 0.20
OUTPUT_DIR=outputs/fpt_synthetic EXPERIMENT=synthetic_articulated_core \
  bash scripts/method.sh --steps "${FPT_STEPS:-1000}" --batch-size "${FPT_BATCH_SIZE:-48}" --train-n "${FPT_TRAIN_N:-20000}" --eval-n "${FPT_EVAL_N:-512}" --flow-scale 0.20
python validate.py --compare
