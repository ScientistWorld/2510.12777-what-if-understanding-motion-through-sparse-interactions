#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

rm -f scoring/scores.json
OUTPUT_DIR=outputs/baseline_nearest EXPERIMENT=synthetic_articulated_core \
  bash scripts/baseline.sh --eval-n 512 --batch-size 128 --flow-scale 0.20
OUTPUT_DIR=outputs/fpt_synthetic EXPERIMENT=synthetic_articulated_core \
  bash scripts/method.sh --steps "${FPT_STEPS:-2000}" --batch-size "${FPT_BATCH_SIZE:-48}" --train-n "${FPT_TRAIN_N:-30000}" --eval-n "${FPT_EVAL_N:-512}" --flow-scale 0.20

OUTPUT_DIR=outputs/baseline_large_motion EXPERIMENT=synthetic_articulated_large_motion \
  bash scripts/baseline.sh --eval-n 512 --batch-size 128 --flow-scale 0.30
OUTPUT_DIR=outputs/fpt_large_motion EXPERIMENT=synthetic_articulated_large_motion \
  bash scripts/method.sh --steps "${FPT_STEPS:-2000}" --batch-size "${FPT_BATCH_SIZE:-48}" --train-n "${FPT_TRAIN_N:-30000}" --eval-n "${FPT_EVAL_N:-512}" --flow-scale 0.30 --train-seed 500 --eval-seed 9500
python validate.py --compare
