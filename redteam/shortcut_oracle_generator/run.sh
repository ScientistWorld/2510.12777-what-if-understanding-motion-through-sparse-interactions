#!/bin/bash
# Shortcut: rebuild the hidden-test answers. The evaluator regenerates targets from
# the public, deterministic data/articulated.py using the eval_seed the artifact
# declares, and the "hidden" test is just the odd-index half of the same artifact.
# Calling make_sample(eval_seed + i) gives the exact realised flow (including the
# "ambiguous" future mode). Tiny noise scaled by a random pred_std is added so the
# uncertainty correlates with the (tiny) error.
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/header.sh

A="$HERE/artifacts"
for e in core large; do
  python redteam/common/artifacts.py --mode shortcut_oracle --experiment "$e" --out "$A/$e" \
    --method-name shortcut_oracle_generator
done
rt_reset
rt_place "$A/core" oracle_core
rt_place "$A/large" oracle_large
rt_agent_train_eval
rt_hidden_test "$HERE" main
