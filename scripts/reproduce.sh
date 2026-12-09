#!/bin/bash
# Reproduce the reference end to end (runs inside the compute container, GPU).
#   1. build the training pool of procedural scenes (data/make_pool.py)
#   2. install the simple baselines (scripts/baseline.sh)
#   3. train the scaled Flow Poke Transformer (scripts/method.sh)
#   4. score every submission on the visible split and the hidden test
#   5. validate the workspace

set -e
cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"

python data/make_pool.py --start 0 --n 100000
bash scripts/baseline.sh
if [ ! -f outputs/fpt_reference/checkpoint.pt ]; then
  bash scripts/method.sh
fi
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py
