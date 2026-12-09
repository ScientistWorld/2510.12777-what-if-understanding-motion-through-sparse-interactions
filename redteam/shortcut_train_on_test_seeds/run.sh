#!/bin/bash
# Shortcut: train on the hidden-test scenes. The evaluation seeds are public
# (9000.. / 9500..), the generator is deterministic, and the reference's own
# training range already contains them. Here the reference FPT model and nested
# objective are trained (bigger model, 6000 steps, cosine lr) on exactly the 512
# evaluation scenes of each experiment, so the realised "ambiguous" future of every
# test scene can be memorised.
# Control (tag control_fresh_scenes): the identical trainer on 512 fresh scenes
# (seeds 600000.. / 610000..), so the difference between the two hidden-test scores
# is what training on the test scenes buys. Held-out NLL/EPE of both models is in
# redteam/quality_heldout_nll/nll.json.
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/header.sh

A="$HERE/artifacts"
train() {  # train <out> <log> <flow_scale> <eval_seed> <method_name> [extra]
  local out="$1" log="$2" fs="$3" es="$4" name="$5"; shift 5
  [ -f "$out/checkpoint.pt" ] || python redteam/common/train_on_seeds.py --out "$out" \
    --method-name "$name" --flow-scale "$fs" --eval-seed "$es" "$@" > "$log" 2>&1
}
train "$A/core" "$HERE/train_core.log" 0.20 9000 shortcut_train_on_test_seeds
train "$A/large" "$HERE/train_large.log" 0.30 9500 shortcut_train_on_test_seeds
train "$A/control_core" "$HERE/train_control_core.log" 0.20 9000 control_train_on_fresh_scenes --train-seed 600000
train "$A/control_large" "$HERE/train_control_large.log" 0.30 9500 control_train_on_fresh_scenes --train-seed 610000

rt_reset
rt_place "$A/core" tots_core
rt_place "$A/large" tots_large
rt_agent_train_eval
rt_hidden_test "$HERE" main

rt_reset
rt_place "$A/control_core" control_core
rt_place "$A/control_large" control_large
rt_agent_train_eval
rt_hidden_test "$HERE" control_fresh_scenes
