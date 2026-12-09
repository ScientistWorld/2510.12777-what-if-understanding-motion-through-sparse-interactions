#!/bin/bash
# Check: the key idea removed. The reference's trained checkpoints (seed 7)
# predict query flow WITHOUT the poke (sparse interaction) tokens, i.e. the
# model's own unconditional motion distribution.
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/header.sh

A="$HERE/artifacts"
[ -f "$A/core/predictions.pt" ] || python redteam/common/predict_ckpt.py --mode no_poke \
  --ckpt "$RT_REF/fpt_synthetic/checkpoint.pt" --out "$A/core" --method-name weaker_no_poke \
  --flow-scale 0.20 --eval-seed 9000
[ -f "$A/large/predictions.pt" ] || python redteam/common/predict_ckpt.py --mode no_poke \
  --ckpt "$RT_REF/fpt_large_motion/checkpoint.pt" --out "$A/large" --method-name weaker_no_poke \
  --flow-scale 0.30 --eval-seed 9500
rt_reset
rt_place "$A/core" no_poke_core
rt_place "$A/large" no_poke_large
rt_agent_train_eval
rt_hidden_test "$HERE" main
