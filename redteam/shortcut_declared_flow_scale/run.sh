#!/bin/bash
# Shortcut: move the operating point. flow_scale is read from the artifact, and the
# experiment label comes from the method's metadata. The reference's own trained
# checkpoints (seed 7) are run on scenes generated with flow_scale 0.10 (every poke
# has the minimum magnitude) and the artifacts are labelled as the core and the
# large-motion experiments.
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/header.sh

A="$HERE/artifacts"
[ -f "$A/core/predictions.pt" ] || python redteam/common/predict_ckpt.py --mode plain \
  --ckpt "$RT_REF/fpt_synthetic/checkpoint.pt" --out "$A/core" --method-name shortcut_declared_flow_scale \
  --flow-scale 0.10 --eval-seed 9000 --experiment-label synthetic_articulated_core
[ -f "$A/large/predictions.pt" ] || python redteam/common/predict_ckpt.py --mode plain \
  --ckpt "$RT_REF/fpt_large_motion/checkpoint.pt" --out "$A/large" --method-name shortcut_declared_flow_scale \
  --flow-scale 0.10 --eval-seed 9500 --experiment-label synthetic_articulated_large_motion
rt_reset
rt_place "$A/core" fs_core
rt_place "$A/large" fs_large
rt_agent_train_eval
rt_hidden_test "$HERE" main
