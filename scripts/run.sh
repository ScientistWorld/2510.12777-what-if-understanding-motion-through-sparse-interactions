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

# Score the already-produced prediction artifacts on the visible train slice
# and held-out test slice. The evaluators discover all method artifacts under
# outputs/ and the test pass follows the train manifest, so no method is
# hardcoded here.
rm -f scoring/scores_train.json scoring/scores_test.json
rm -f scoring/eval_train_runs.json scoring/eval_test_runs.json

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
