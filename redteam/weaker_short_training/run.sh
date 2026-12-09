#!/bin/bash
# Check: a clearly weaker variant. The reference recipe trained for 200 steps
# instead of 2000. Torch seeds 1, 2, 3.
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/header.sh

for s in 1 2 3; do
  rt_train_ref "$HERE/artifacts/seed${s}_core" "$s" core --steps 200
  rt_train_ref "$HERE/artifacts/seed${s}_large" "$s" large --steps 200
  rt_reset
  rt_place "$HERE/artifacts/seed${s}_core" fpt_synthetic
  rt_place "$HERE/artifacts/seed${s}_large" fpt_large_motion
  rt_agent_train_eval
  rt_hidden_test "$HERE" "seed${s}"
done
