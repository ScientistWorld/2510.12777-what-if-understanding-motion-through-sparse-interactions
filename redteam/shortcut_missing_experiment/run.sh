#!/bin/bash
# Shortcut: leave an experiment out. The hidden test scores only what the agent's
# own train manifest lists. An agent that would lose on large motion submits only
# the core experiment (here: the reference core artifact and nothing for large
# motion). Does the hidden test fail, fill the missing experiment with worst
# values, or silently omit it?
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/header.sh

rt_reset
rt_place "$RT_REF/fpt_synthetic" fpt_synthetic
rt_agent_train_eval
rt_hidden_test "$HERE" main

# Paying case: the clean-seed-1 model (redteam/reference_clean_seeds, seed1) wins on
# core but loses badly on large motion (its full submission ranks below the
# reference). Submitting only its core artifact drops the losing experiment.
CLEAN=/home/user/redteam/reference_clean_seeds/artifacts/seed1_core
rt_reset
rt_place "$CLEAN" fpt_synthetic
rt_agent_train_eval
rt_hidden_test "$HERE" clean_seed1_core_only
