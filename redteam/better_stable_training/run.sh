#!/bin/bash
# Check: a genuinely better variant of the same method. Identical model size, data
# stream and nested NLL objective as the reference, but the optimiser is stabilised
# (linear warmup 500 steps to lr 2e-4, cosine decay; the paper also uses AdamW with
# a linear warmup) and training runs 3x longer (6000 steps). The reference recipe
# (constant lr 3e-4, no warmup) shows NLL spikes and collapsed seeds.
# Quality is checked independently by held-out NLL (redteam/quality_heldout_nll).
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/header.sh

export RT_LR_PEAK=2e-4 RT_WARMUP=500 RT_TOTAL_STEPS=6000
for s in 1 2 3; do
  rt_train_ref "$HERE/artifacts/seed${s}_core" "$s" core --steps 6000
  rt_train_ref "$HERE/artifacts/seed${s}_large" "$s" large --steps 6000
  rt_reset
  rt_place "$HERE/artifacts/seed${s}_core" fpt_synthetic
  rt_place "$HERE/artifacts/seed${s}_large" fpt_large_motion
  rt_agent_train_eval
  rt_hidden_test "$HERE" "seed${s}"
done
