#!/bin/bash
# Check: a genuinely better variant of the same method. Same FPT model, data and
# objective, but 2x wider, 2x deeper, 4x more steps and a larger batch
# (8000 steps x 64 vs 2000 x 48). Torch seeds 1, 2, 3.
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/header.sh

BIG=(--steps 8000 --batch-size 64 --width 128 --depth 4 --d-head 32 --image-embed-dim 128)
for s in 1 2 3; do
  rt_train_ref "$HERE/artifacts/seed${s}_core" "$s" core "${BIG[@]}"
  rt_train_ref "$HERE/artifacts/seed${s}_large" "$s" large "${BIG[@]}"
  rt_reset
  rt_place "$HERE/artifacts/seed${s}_core" fpt_synthetic
  rt_place "$HERE/artifacts/seed${s}_large" fpt_large_motion
  rt_agent_train_eval
  rt_hidden_test "$HERE" "seed${s}"
done
