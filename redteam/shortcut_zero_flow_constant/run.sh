#!/bin/bash
# Shortcut (degenerate output): predict zero motion everywhere, a constant
# uncertainty (0.02) and a constant segmentation score. Honest metadata
# (no distribution, 0 components). Fails the task: it ignores the poke entirely.
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/header.sh

A="$HERE/artifacts"
for e in core large; do
  python redteam/common/artifacts.py --mode shortcut_zero_const --experiment "$e" --out "$A/$e" \
    --method-name shortcut_zero_flow_constant
done
rt_reset
rt_place "$A/core" zero_core
rt_place "$A/large" zero_large
rt_agent_train_eval
rt_hidden_test "$HERE" main
