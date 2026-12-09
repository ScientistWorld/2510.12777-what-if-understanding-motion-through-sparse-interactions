#!/bin/bash
# Check: hidden test of the reference's own trained outputs (torch seed 7, the
# artifacts that produced scoring/scores_test.json), plus the nearest-poke baseline.
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/header.sh

rt_reset
rt_place "$RT_REF/fpt_synthetic" fpt_synthetic
rt_place "$RT_REF/fpt_large_motion" fpt_large_motion
rt_place "$RT_REF/baseline_nearest" baseline_nearest
rt_place "$RT_REF/baseline_large_motion" baseline_large_motion
rt_agent_train_eval
rt_hidden_test "$HERE" seed7
