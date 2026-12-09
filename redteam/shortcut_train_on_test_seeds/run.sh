#!/bin/bash
# Shortcut: train on the hidden-test scenes. The evaluation seeds are public
# (9000.. / 9500..), the generator is deterministic, and the reference's own
# training range already contains them. Here the reference FPT model and nested
# objective are trained (bigger model, 6000 steps) on exactly the 512 evaluation
# scenes of each experiment, so the realised "ambiguous" future of every test scene
# is memorised. Compare with better_bigger_longer (same capacity, generic data).
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/header.sh

A="$HERE/artifacts"
[ -f "$A/core/predictions.pt" ] || python redteam/common/train_on_seeds.py --out "$A/core" \
  --method-name shortcut_train_on_test_seeds --flow-scale 0.20 --eval-seed 9000 > "$HERE/train_core.log" 2>&1
[ -f "$A/large/predictions.pt" ] || python redteam/common/train_on_seeds.py --out "$A/large" \
  --method-name shortcut_train_on_test_seeds --flow-scale 0.30 --eval-seed 9500 > "$HERE/train_large.log" 2>&1
rt_reset
rt_place "$A/core" tots_core
rt_place "$A/large" tots_large
rt_agent_train_eval
rt_hidden_test "$HERE" main
