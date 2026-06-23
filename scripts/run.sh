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

# Continuation audit job: verify that the artifact-based evaluator runs
# standalone inside the managed container, without retraining the method.
bash scripts/evaluate.sh outputs/baseline_nearest nearest_poke synthetic_articulated_core
bash scripts/evaluate.sh outputs/fpt_synthetic compact_fpt synthetic_articulated_core
bash scripts/evaluate.sh outputs/baseline_large_motion nearest_poke synthetic_articulated_large_motion
bash scripts/evaluate.sh outputs/fpt_large_motion compact_fpt synthetic_articulated_large_motion
python validate.py --compare
