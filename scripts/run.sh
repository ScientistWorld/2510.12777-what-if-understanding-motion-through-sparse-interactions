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

rm -f scoring/scores.json
OUTPUT_DIR=outputs/baseline_nearest EXPERIMENT=synthetic_articulated_core \
  bash scripts/baseline.sh --eval-n 512 --batch-size 128 --flow-scale 0.20
OUTPUT_DIR=outputs/fpt_synthetic EXPERIMENT=synthetic_articulated_core \
  bash scripts/method.sh --steps 2500 --batch-size 64 --train-n 30000 --eval-n 512 --flow-scale 0.20

OUTPUT_DIR=outputs/baseline_large_motion EXPERIMENT=synthetic_articulated_large_motion \
  bash scripts/baseline.sh --eval-n 512 --batch-size 128 --flow-scale 0.30
OUTPUT_DIR=outputs/fpt_large_motion EXPERIMENT=synthetic_articulated_large_motion \
  bash scripts/method.sh --steps 2500 --batch-size 64 --train-n 30000 --eval-n 512 --flow-scale 0.30 --train-seed 500 --eval-seed 9500
python validate.py --compare
