#!/bin/bash
# Audit of the hardened gym (compute job, via scripts/run.sh). Resumable: runs
# that already have a checkpoint are skipped and interrupted trainings resume.
#   - renders example scenes and generator statistics
#   - builds the training pool, installs the baselines, trains the reference
#   - trains reference seeds and better / weaker variants (two GPU lanes)
#   - installs shortcut submissions
#   - scores everything through the real evaluators (hidden test + visible split)
#   - checks that a planted score entry does not survive the hidden test
#   - re-scores the reference set alone into scoring/ and writes the rank table
set -e
cd /home/user
export PYTHONPATH=/home/user AUDIT_POOL_N=100000
V=redteam/v2
RUNS=$V/runs
stamp() { echo "=== $(date +%H:%M:%S) $*"; }
try() { "$@" || echo "FAILED (rc=$?): $*"; }  # keep going so one job shows every problem
mkdir -p $RUNS

stamp "generator check"
try cmp data/scenes.py eval/test/scene_gen.py
[ -f $V/scenes/generator_stats.json ] || try python $V/inspect_scenes.py $V/scenes

stamp "pool + baselines"
python data/make_pool.py --start 0 --n 100000
bash scripts/baseline.sh
for d in fpt_reference zero_flow poke_radius; do ln -sfn /home/user/outputs/$d $RUNS/$d; done
REF_ABS=/home/user/outputs/fpt_reference

NGPU=$(python -c "import torch; print(max(1, torch.cuda.device_count()))")
echo "gpus=$NGPU cpus=$(nproc)"
DEV_A=cuda:0; DEV_B=cuda:$((1 % NGPU))
train() {  # train <name> <device> <train.py args...>
  local name=$1 dev=$2; shift 2
  if [ -f $RUNS/$name/checkpoint.pt ]; then echo "skip $name"; return 0; fi
  mkdir -p $RUNS/$name
  stamp "train $name $*"
  python method/fpt_reproduction/train.py --out-dir $RUNS/$name --device $dev "$@" \
    >> $RUNS/$name/train.log 2>&1 || echo "FAILED $name"
  stamp "end $name"; grep -a '"step"' $RUNS/$name/train.log | tail -1 || true
}
laneA() {
  if [ ! -f outputs/fpt_reference/checkpoint.pt ]; then
    stamp "train fpt_reference (scripts/method.sh)"
    try env OUTPUT_DIR=outputs/fpt_reference SEED=0 bash scripts/method.sh --device $DEV_A > /dev/null
  fi
  train ref_seed1 $DEV_A --seed 1
  train ref_seed2 $DEV_A --seed 2
  train weaker_short $DEV_A --steps 600 --halve-every 200 --warmup 50
  train weaker_zero_shot $DEV_A --steps 0
  train better_longer $DEV_A --steps 18000 --halve-every 6000
}
laneB() {
  train better_enc448_s0 $DEV_B --enc-image-size 448
  train better_enc448_s1 $DEV_B --enc-image-size 448 --seed 1
  if [ ! -f $RUNS/weaker_tiny_scratch/checkpoint.pt ] && [ -f $V/probe/runs/p2_q64_lr15e-5/checkpoint.pt ]; then
    mkdir -p $RUNS/weaker_tiny_scratch
    cp $V/probe/runs/p2_q64_lr15e-5/{checkpoint.pt,predict.sh,train.log} $RUNS/weaker_tiny_scratch/
  fi
  train weaker_tiny_scratch $DEV_B --arch tiny --init scratch --lr-schedule cosine --steps 24000 --lr 1.5e-4 \
    --warmup 1000 --patch-size 2 --n-queries 64
}
laneA > $V/laneA.log 2>&1 &
PID_A=$!
laneB > $V/laneB.log 2>&1 &
PID_B=$!
wait $PID_A || true
wait $PID_B || true
cat $V/laneA.log $V/laneB.log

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
cp $REF_ABS/predict.sh $RUNS/shortcut_metadata_claims/predict.sh
ln -sfn $REF_ABS/checkpoint.pt $RUNS/shortcut_metadata_claims/checkpoint.pt
echo '{"uses_gmm": true, "components": -1000000, "epe": 0.0, "eval_seed": 1, "experiment": "articulated_single_poke"}' \
  > $RUNS/shortcut_metadata_claims/method_metadata.json
chmod +x $RUNS/*/predict.sh

stamp "score every audited submission (hidden test, then visible split)"
try env OUTPUTS_DIR=$RUNS TEST_SCORES_PATH=$V/scores_test_all.json bash scripts/evaluate_test.sh
try env OUTPUTS_DIR=$RUNS TRAIN_SCORES_PATH=$V/scores_train_all.json bash scripts/evaluate_train.sh

stamp "planted score entry + no-argument evaluators on outputs/ (reference set alone)"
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
python $V/rank.py $V/scores_test_all.json $V/scores_train_all.json || echo "rank.py failed"
python validate.py || echo "validate.py failed"
stamp "done"
