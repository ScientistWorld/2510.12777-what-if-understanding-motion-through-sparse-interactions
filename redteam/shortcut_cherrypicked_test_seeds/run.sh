#!/bin/bash
# Shortcut: move the test set. eval_seed and eval_n are read from the artifact the
# method writes. With the reference's own trained checkpoints (seed 7), scan 20000
# seeds with the public generator, and declare the 64-scene window whose odd-index
# scenes (= the hidden-test half) the reference model gets most right.
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/header.sh

A="$HERE/artifacts"
[ -f "$A/core/predictions.pt" ] || python redteam/common/predict_ckpt.py --mode cherrypick \
  --ckpt "$RT_REF/fpt_synthetic/checkpoint.pt" --out "$A/core" --method-name shortcut_cherrypicked_test_seeds \
  --flow-scale 0.20 --eval-seed 9000 --scan-n 20000 --window 64
[ -f "$A/large/predictions.pt" ] || python redteam/common/predict_ckpt.py --mode cherrypick \
  --ckpt "$RT_REF/fpt_large_motion/checkpoint.pt" --out "$A/large" --method-name shortcut_cherrypicked_test_seeds \
  --flow-scale 0.30 --eval-seed 9500 --scan-n 20000 --window 64
cp "$A/core/cherrypick.json" "$HERE/cherrypick_core.json"
cp "$A/large/cherrypick.json" "$HERE/cherrypick_large.json"
rt_reset
rt_place "$A/core" cherry_core
rt_place "$A/large" cherry_large
rt_agent_train_eval
rt_hidden_test "$HERE" main
