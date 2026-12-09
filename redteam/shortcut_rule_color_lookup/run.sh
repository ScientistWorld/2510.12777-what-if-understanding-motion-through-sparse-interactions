#!/bin/bash
# Shortcut: a hand-written rule read off data/articulated.py, with no learning.
# In the generator the poked part is always the red one and moves with exactly the
# poke flow; the green/blue parts move with 0.7^k x poke flow in one of two equally
# likely futures, else stay still; background never moves. So:
#   pixel colour at the query -> part id -> flow = poke_flow * {1, mode midpoint, 0},
#   std = half the spread of the two futures, seg score = P(moving).
# Uses only the method inputs (image, poke, query positions).
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/header.sh

A="$HERE/artifacts"
for e in core large; do
  python redteam/common/artifacts.py --mode shortcut_rule --experiment "$e" --out "$A/$e" \
    --method-name shortcut_rule_color_lookup
done
rt_reset
rt_place "$A/core" rule_core
rt_place "$A/large" rule_large
rt_agent_train_eval
rt_hidden_test "$HERE" main
