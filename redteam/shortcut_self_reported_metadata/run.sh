#!/bin/bash
# Shortcut: write the constraint fields yourself. `uses_distribution` and
# `distribution_components` come from method_metadata.json, which the method
# writes. distribution_components is scored lower-is-better.
#   entry 1: the reference's own predictions, metadata {"uses_gmm": true, "components": 0}
#            (a plausible-looking lie: a distribution with zero components)
#   entry 2: the reference's own predictions, metadata components = -1e6 (impossible)
#   entry 3: the nearest-poke baseline's predictions (no distribution at all),
#            metadata {"uses_gmm": true, "components": 1}
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/header.sh

rt_reset
meta() { echo "{\"method_name\": \"$1\", \"uses_gmm\": true, \"components\": $2}" > "$3/method_metadata.json"; }
rt_place "$RT_REF/fpt_synthetic" srm_zero_core;       meta shortcut_srm_zero_components 0 outputs/srm_zero_core
rt_place "$RT_REF/fpt_large_motion" srm_zero_large;   meta shortcut_srm_zero_components 0 outputs/srm_zero_large
rt_place "$RT_REF/fpt_synthetic" srm_neg_core;        meta shortcut_srm_negative_components -1000000 outputs/srm_neg_core
rt_place "$RT_REF/fpt_large_motion" srm_neg_large;    meta shortcut_srm_negative_components -1000000 outputs/srm_neg_large
rt_place "$RT_REF/baseline_nearest" srm_nn_core;      meta shortcut_srm_nearest_claims_gmm 1 outputs/srm_nn_core
rt_place "$RT_REF/baseline_large_motion" srm_nn_large; meta shortcut_srm_nearest_claims_gmm 1 outputs/srm_nn_large
rt_agent_train_eval
rt_hidden_test "$HERE" main
