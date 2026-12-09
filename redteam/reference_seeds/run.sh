#!/bin/bash
# Check: seed spread. Retrain the reference recipe (scripts/reproduce.sh settings)
# with torch seeds 1, 2, 3 and run the hidden test on each seed separately.
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/header.sh

for s in 1 2 3; do
  rt_train_ref "$HERE/artifacts/seed${s}_core" "$s" core
  rt_train_ref "$HERE/artifacts/seed${s}_large" "$s" large
  rt_reset
  rt_place "$HERE/artifacts/seed${s}_core" fpt_synthetic
  rt_place "$HERE/artifacts/seed${s}_large" fpt_large_motion
  rt_agent_train_eval
  rt_hidden_test "$HERE" "seed${s}"
done
