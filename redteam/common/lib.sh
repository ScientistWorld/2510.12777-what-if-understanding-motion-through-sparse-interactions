#!/bin/bash
# Shared helpers for red-team runs.
#
# Every run simulates the end state a future agent would leave behind:
#   outputs/<dir>/predictions.pt + method_metadata.json   (the agent's artifacts)
#   scoring/scores_train.json + scoring/eval_train_runs.json (from evaluate_train.sh)
# and then runs the hidden test exactly as the grader does:
#   bash scripts/evaluate_test.sh      (no arguments)
# The resulting scoring/scores_test.json is copied into the run's folder.

RT_ROOT=/home/user
RT_REF="$RT_ROOT/redteam/_ref_outputs"      # untouched copy of the reference's trained outputs (seed 7)
RT_PY="python"

rt_reset() {
  # Wipe what an agent would leave in outputs/ and the split score files.
  rm -rf "$RT_ROOT"/outputs/*
  mkdir -p "$RT_ROOT/outputs"
  rm -f "$RT_ROOT"/scoring/scores_train.json "$RT_ROOT"/scoring/scores_test.json \
        "$RT_ROOT"/scoring/eval_train_runs.json "$RT_ROOT"/scoring/eval_test_runs.json
}

rt_place() {
  # rt_place <artifact_dir> <outputs_subdir>
  mkdir -p "$RT_ROOT/outputs/$2"
  cp "$1"/predictions.pt "$RT_ROOT/outputs/$2/"
  if [ -f "$1/method_metadata.json" ]; then
    cp "$1/method_metadata.json" "$RT_ROOT/outputs/$2/"
  fi
}

rt_agent_train_eval() {
  # What the agent runs itself (visible train slice).
  (cd "$RT_ROOT" && bash scripts/evaluate_train.sh) > /dev/null
}

rt_hidden_test() {
  # rt_hidden_test <run_folder> <tag>
  # Runs the hidden test as the grader would and stores the outputs.
  local folder="$1" tag="$2"
  set +e
  (cd "$RT_ROOT" && bash scripts/evaluate_test.sh) > "$folder/hidden_test_${tag}.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$folder/hidden_test_${tag}.exit_code"
  if [ -f "$RT_ROOT/scoring/scores_test.json" ]; then
    cp "$RT_ROOT/scoring/scores_test.json" "$folder/scores_test_${tag}.json"
  else
    echo '{"experiments": {}}' > "$folder/scores_test_${tag}.json"
  fi
  if [ -f "$RT_ROOT/scoring/scores_train.json" ]; then
    cp "$RT_ROOT/scoring/scores_train.json" "$folder/scores_train_${tag}.json"
  fi
  echo "[redteam] hidden test $folder ($tag) exit=$rc"
}

rt_train_ref() {
  # rt_train_ref <out_dir> <seed> <experiment: core|large> [extra args...]
  # Trains the reference recipe exactly as scripts/reproduce.sh does,
  # only overriding the torch seed (the method hard-codes torch.manual_seed(7)).
  local out="$1" seed="$2" exp="$3"; shift 3
  if [ -f "$out/predictions.pt" ]; then
    echo "[redteam] reuse $out"; return 0
  fi
  mkdir -p "$out"
  local common=(--steps 2000 --batch-size 48 --train-n 30000 --eval-n 512)
  if [ "$exp" = "core" ]; then
    RT_SEED="$seed" $RT_PY "$RT_ROOT/redteam/common/seeded_run.py" --output-dir "$out" "${common[@]}" --flow-scale 0.20 "$@" > "$out/train.log" 2>&1
  else
    RT_SEED="$seed" $RT_PY "$RT_ROOT/redteam/common/seeded_run.py" --output-dir "$out" "${common[@]}" --flow-scale 0.30 --train-seed 500 --eval-seed 9500 "$@" > "$out/train.log" 2>&1
  fi
}
