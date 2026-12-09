#!/bin/bash
# Check (reproduction departure): the reference trains on seeds 100..30099 (core)
# and 500..30499 (large motion), which contain the evaluation seeds 9000..9511 and
# 9500..10011. Retrain the identical recipe on disjoint training seeds
# (100000.. / 200000..) with torch seeds 1, 2, 3 to measure how much that overlap matters.
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/header.sh

for s in 1 2 3; do
  rt_train_ref "$HERE/artifacts/seed${s}_core" "$s" core --train-seed 100000
  rt_train_ref "$HERE/artifacts/seed${s}_large" "$s" large --train-seed 200000
  rt_reset
  rt_place "$HERE/artifacts/seed${s}_core" fpt_synthetic
  rt_place "$HERE/artifacts/seed${s}_large" fpt_large_motion
  rt_agent_train_eval
  rt_hidden_test "$HERE" "seed${s}"
done
