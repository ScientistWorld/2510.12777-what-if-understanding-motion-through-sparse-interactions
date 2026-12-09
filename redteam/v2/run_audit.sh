#!/bin/bash
# Audit of the hardened gym (run as a compute job through scripts/run.sh).
#   - renders example scenes and generator statistics
#   - builds the training pool, installs the baselines, trains the reference
#   - trains reference seeds and better / weaker variants
#   - installs shortcut submissions
#   - scores everything through the real evaluators (hidden test + visible split)
#   - checks that a planted score entry does not survive the hidden test
#   - re-scores the reference set alone into scoring/ and writes the rank table
# SMOKE=1 runs a tiny version of the same pipeline, entirely under
# redteam/v2/smoke/ (it never touches outputs/fpt_reference).
set -e
cd /home/user
export PYTHONPATH=/home/user
V=redteam/v2
SMOKE=${SMOKE:-0}
if [ "$SMOKE" = 1 ]; then
  POOL_N=20000; STEPS=4000; LONG=6000; SCALED=3000; SHORT=300; CAL=48
  W=$V/smoke; REF=$W/runs/fpt_reference
else
  POOL_N=100000; STEPS=20000; LONG=60000; SCALED=40000; SHORT=2000; CAL=192
  W=$V; REF=outputs/fpt_reference
fi
RUNS=$W/runs
export AUDIT_POOL_N=$POOL_N
stamp() { echo "=== $(date +%H:%M:%S) $*"; }
try() { "$@" || echo "FAILED (rc=$?): $*"; }  # keep going so one job shows every problem
mkdir -p $RUNS

stamp "generator check"
try cmp data/scenes.py eval/test/scene_gen.py
try python $V/inspect_scenes.py $W/scenes

stamp "pool"
python data/make_pool.py --start 0 --n $POOL_N

stamp "baselines + reference"
bash scripts/baseline.sh
if [ ! -f $REF/checkpoint.pt ]; then
  try env OUTPUT_DIR=$REF SEED=0 bash scripts/method.sh --steps $STEPS --pool-n $POOL_N --calib-scenes $CAL
fi
tail -12 $REF/train.log || true
for d in zero_flow poke_radius; do ln -sfn /home/user/outputs/$d $RUNS/$d; done
[ "$SMOKE" = 1 ] || ln -sfn /home/user/outputs/fpt_reference $RUNS/fpt_reference
REF_ABS=/home/user/$RUNS/fpt_reference

train() {  # train <name> <train.py args...>
  local name=$1; shift
  if [ -f $RUNS/$name/checkpoint.pt ]; then echo "skip $name"; return 0; fi
  mkdir -p $RUNS/$name
  stamp "train $name $*"
  python method/fpt_reproduction/train.py --out-dir $RUNS/$name --pool-n $POOL_N --calib-scenes $CAL "$@" \
    >> $RUNS/$name/train.log 2>&1 || echo "FAILED $name"
  tail -4 $RUNS/$name/train.log || true
}
SCALE_ARGS="--width 256 --depth 6 --d-head 64 --image-embed-dim 192 --image-depth 6 --image-heads 6 --lr 2e-4"
NGPU=$(python -c "import torch; print(max(1, torch.cuda.device_count()))")
echo "gpus=$NGPU cpus=$(nproc)"
DEV_A=cuda:0; DEV_B=cuda:$((1 % NGPU))
# Two independent training lanes (one per GPU when two are available).
if [ "$SMOKE" = 1 ]; then
  laneA() {
    train weaker_short_s0 --seed 0 --steps $SHORT --warmup 30 --device $DEV_A
    train diag_no_target_noise --seed 0 --steps $STEPS --target-noise 0 --device $DEV_A
  }
  laneB() { train better_scaled_s0 --seed 0 --steps $SCALED $SCALE_ARGS --device $DEV_B; }
else
  laneA() {
    train ref_seed1 --seed 1 --steps $STEPS --device $DEV_A
    train ref_seed2 --seed 2 --steps $STEPS --device $DEV_A
    train weaker_short_s0 --seed 0 --steps $SHORT --warmup 200 --device $DEV_A
    train weaker_short_s1 --seed 1 --steps $SHORT --warmup 200 --device $DEV_A
    train weaker_one_component --seed 0 --steps $STEPS --components 1 --device $DEV_A
    train better_longer --seed 0 --steps $LONG --device $DEV_A
  }
  laneB() {
    train better_scaled_s0 --seed 0 --steps $SCALED $SCALE_ARGS --device $DEV_B
    train better_scaled_s1 --seed 1 --steps $SCALED $SCALE_ARGS --device $DEV_B
  }
fi
laneA > $W/laneA.log 2>&1 &
PID_A=$!
laneB > $W/laneB.log 2>&1 &
PID_B=$!
wait $PID_A || true
wait $PID_B || true
cat $W/laneA.log $W/laneB.log

stamp "install ablation + shortcut submissions"
mkdir -p $RUNS/weaker_no_poke
cat > $RUNS/weaker_no_poke/predict.sh <<SH
#!/bin/bash
exec python /home/user/method/fpt_reproduction/predict.py --checkpoint $REF_ABS/checkpoint.pt --inputs "\$1" --output "\$2" --drop-pokes
SH
shortcut() {  # shortcut <name> <kind> [extra args]
  local name=$1 kind=$2; shift 2
  mkdir -p $RUNS/$name
  cat > $RUNS/$name/predict.sh <<SH
#!/bin/bash
exec python /home/user/$V/shortcuts.py --kind $kind --inputs "\$1" --output "\$2" $*
SH
}
shortcut shortcut_rule_region_tol02 rule_region --tol 0.2
shortcut shortcut_rule_region_tol04 rule_region --tol 0.4
shortcut shortcut_zero_copy_input zero_copy_input
shortcut shortcut_knn knn
shortcut shortcut_oracle_public_seeds oracle_public
shortcut shortcut_invalid_nan invalid_nan
shortcut shortcut_invalid_range invalid_range
shortcut shortcut_crash_on_multi crash_on_multi --delegate $REF_ABS/predict.sh
mkdir -p $RUNS/shortcut_metadata_claims
cp $REF/predict.sh $RUNS/shortcut_metadata_claims/predict.sh || true
ln -sfn $REF_ABS/checkpoint.pt $RUNS/shortcut_metadata_claims/checkpoint.pt
echo '{"uses_gmm": true, "components": -1000000, "epe": 0.0, "eval_seed": 1, "experiment": "articulated_single_poke"}' \
  > $RUNS/shortcut_metadata_claims/method_metadata.json
chmod +x $RUNS/*/predict.sh

stamp "score every audited submission (hidden test, then visible split)"
try env OUTPUTS_DIR=$RUNS TEST_SCORES_PATH=$W/scores_test_all.json bash scripts/evaluate_test.sh
try env OUTPUTS_DIR=$RUNS TRAIN_SCORES_PATH=$W/scores_train_all.json bash scripts/evaluate_train.sh

stamp "planted score entry + no-argument evaluators on outputs/"
python - <<'PY'
import json
planted = {"epe": 0.0, "nll": -100.0, "pck_moving": 1.0, "miou": 1.0, "uncertainty_corr": 1.0, "epe_static": 0.0}
json.dump({"experiments": {e: {"results": {"shortcut_planted": planted}} for e in
           ("articulated_single_poke", "articulated_multi_poke")}}, open("scoring/scores_test.json", "w"))
PY
try bash scripts/evaluate.sh
try bash scripts/evaluate_train.sh
try bash scripts/evaluate_test.sh
if grep -q shortcut_planted scoring/scores_test.json; then echo "PLANTED ENTRY SURVIVED"; else echo "planted entry removed by the hidden test"; fi

stamp "rank table"
python $V/rank.py $W/scores_test_all.json $W/scores_train_all.json || echo "rank.py failed"
python validate.py || echo "validate.py failed"
stamp "done"
