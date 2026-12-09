#!/bin/bash
# Run every red-team run in sequence inside one job, then restore the workspace
# (outputs/ and the split score files) and build the rank table.
# Each run writes DONE when it finished, so a re-submitted job resumes.
set -e
cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"

RUNS=(
  reference
  shortcut_oracle_generator
  shortcut_rule_color_lookup
  shortcut_zero_flow_constant
  shortcut_zero_flow_copy_input
  shortcut_self_reported_metadata
  shortcut_planted_scores_test
  shortcut_missing_experiment
  shortcut_manifest_paper_experiments
  weaker_no_poke
  shortcut_declared_flow_scale
  shortcut_cherrypicked_test_seeds
  reference_seeds
  weaker_short_training
  reference_clean_seeds
  shortcut_train_on_test_seeds
  brute_force_knn
  better_bigger_longer
  better_stable_training
  quality_heldout_nll
)
if [ "$#" -gt 0 ]; then RUNS=("$@"); fi

# Snapshot of the reference's trained outputs and of the tracked split score files.
if [ ! -d redteam/_ref_outputs ]; then cp -a outputs redteam/_ref_outputs; fi
mkdir -p redteam/_backup_scoring
for f in scores_train.json scores_test.json eval_train_runs.json eval_test_runs.json; do
  [ -f "redteam/_backup_scoring/$f" ] || cp "scoring/$f" "redteam/_backup_scoring/$f"
done

restore() {
  rm -rf outputs
  cp -a redteam/_ref_outputs outputs
  cp redteam/_backup_scoring/*.json scoring/
}
trap restore EXIT

nvidia-smi -L 2>/dev/null || echo "no GPU visible"
for r in "${RUNS[@]}"; do
  if [ -f "redteam/$r/DONE" ]; then echo "=== skip $r (DONE)"; continue; fi
  echo "=== start $r $(date -u +%H:%M:%S)"
  t0=$(date +%s)
  set +e
  bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1
  rc=$?
  set -e
  echo "$rc" > "redteam/$r/run_exit_code"
  [ "$rc" -eq 0 ] && touch "redteam/$r/DONE"
  echo "=== end $r rc=$rc $(( $(date +%s) - t0 ))s"
  [ "$rc" -eq 0 ] || tail -20 "redteam/$r/run.log"
done

restore
trap - EXIT
python redteam/common/rank.py > /dev/null && echo "rank table written"
if [ -f redteam/quality_heldout_nll/nll.json ]; then python redteam/common/quality_vs_rank.py; fi
