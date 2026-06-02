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
bash scripts/baseline.sh --eval-n 512 --batch-size 128
bash scripts/method.sh --steps 2500 --batch-size 64 --train-n 30000 --eval-n 512
python validate.py --compare
