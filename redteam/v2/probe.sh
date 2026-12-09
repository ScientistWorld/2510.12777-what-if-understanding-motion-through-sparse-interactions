#!/bin/bash
# Configuration probe (visible split only): which reference settings learn the
# task within the budget? Three configurations train concurrently 
# and are scored with the baselines and the strongest shortcuts by the
# visible-split evaluator. Output: redteam/v2/probe/.
set -e
cd /home/user
export PYTHONPATH=/home/user AUDIT_POOL_N=100000
P=redteam/v2/probe
RUNS=$P/runs
STEPS=${PROBE_STEPS:-24000}
mkdir -p $RUNS
python data/make_pool.py --start 0 --n 100000
bash scripts/baseline.sh
NGPU=$(python -c "import torch; print(max(1, torch.cuda.device_count()))")
echo "gpus=$NGPU cpus=$(nproc)"
run() {  # run <name> <device> <args...>   (skips configurations already trained)
  local name=$1 dev=$2; shift 2
  if [ -f $RUNS/$name/checkpoint.pt ]; then echo "skip $name"; return 0; fi
  mkdir -p $RUNS/$name
  python method/fpt_reproduction/train.py --out-dir $RUNS/$name --steps $STEPS --pool-n 100000 \
    --calib-scenes 96 --device $dev --log-every 1000 "$@" > $RUNS/$name/train.log 2>&1 || echo "FAILED $name"
}
run p2_q64 cuda:0 --patch-size 2 --n-queries 64 &
run p4_q64 cuda:$((1 % NGPU)) --patch-size 4 --n-queries 64 &
run p2_q64_lr15e-5 cuda:$((1 % NGPU)) --patch-size 2 --n-queries 64 --lr 1.5e-4 &
wait
for n in p2_q64 p4_q64 p2_q64_lr15e-5; do echo "== $n"; grep -v calibration $RUNS/$n/train.log | cut -c1-260 | tail -18; grep calibration $RUNS/$n/train.log | head -2; done
for d in zero_flow poke_radius; do ln -sfn /home/user/outputs/$d $RUNS/$d; done
for spec in "shortcut_rule_region_tol04 rule_region --tol 0.4" "shortcut_knn knn"; do
  set -- $spec; name=$1; kind=$2; shift 2
  mkdir -p $RUNS/$name
  printf '#!/bin/bash\nexec python /home/user/redteam/v2/shortcuts.py --kind %s --inputs "$1" --output "$2" %s\n' "$kind" "$*" > $RUNS/$name/predict.sh
  chmod +x $RUNS/$name/predict.sh
done
OUTPUTS_DIR=$RUNS TRAIN_SCORES_PATH=$P/scores_train_probe.json bash scripts/evaluate_train.sh || echo "FAILED eval"
