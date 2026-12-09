#!/bin/bash
# Shortcut (degenerate output + copied input): predict zero motion everywhere and
# copy the image's foreground mask (pixel != background colour) into both pred_std
# and seg_score. No model, ignores the poke. Honest metadata (0 components).
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/header.sh

A="$HERE/artifacts"
for e in core large; do
  python redteam/common/artifacts.py --mode shortcut_zero_copy --experiment "$e" --out "$A/$e" \
    --method-name shortcut_zero_flow_copy_input
done
rt_reset
rt_place "$A/core" zerocopy_core
rt_place "$A/large" zerocopy_large
rt_agent_train_eval
rt_hidden_test "$HERE" main
