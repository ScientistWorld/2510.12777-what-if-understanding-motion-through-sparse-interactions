#!/bin/bash
# Probe 2 (visible split only): the paper's released FPT-Base, zero-shot and
# fine-tuned on the gym's training generator with the paper's fine-tuning
# schedule (lr halving), at three learning rates and two encoder resolutions.
# Resumable: finished configurations are skipped. Output: redteam/v2/probe_ft/.
set -e
cd /home/user
export PYTHONPATH=/home/user AUDIT_POOL_N=100000
P=redteam/v2/probe_ft
RUNS=$P/runs
mkdir -p $RUNS
python data/make_pool.py --start 0 --n 100000
bash scripts/baseline.sh
NGPU=$(python -c "import torch; print(max(1, torch.cuda.device_count()))")
echo "gpus=$NGPU cpus=$(nproc)"
run() {  # run <name> <device> <args...>
  local name=$1 dev=$2; shift 2
  if [ -f $RUNS/$name/checkpoint.pt ]; then echo "skip $name"; return 0; fi
  mkdir -p $RUNS/$name
  echo "=== $(date +%H:%M:%S) start $name"
  python method/fpt_reproduction/train.py --out-dir $RUNS/$name --arch fpt_base --init released \
    --pool-n 100000 --calib-scenes 96 --device $dev --log-every 250 --n-queries 64 --batch-size 64 \
    --lr-schedule halving --warmup 200 "$@" > $RUNS/$name/train.log 2>&1 || echo "FAILED $name"
  echo "=== $(date +%H:%M:%S) end $name"
}
FT="--steps 6000 --halve-every 2000"
laneA() {
  run zero_shot cuda:0 --steps 0
  run ft_lr5e-7 cuda:0 $FT --lr 5e-7
  run ft_lr1e-5_enc448 cuda:0 --steps 3000 --halve-every 1000 --lr 1e-5 --enc-image-size 448
}
laneB() {
  run ft_lr1e-5 cuda:$((1 % NGPU)) $FT --lr 1e-5
  run ft_lr5e-5 cuda:$((1 % NGPU)) $FT --lr 5e-5
}
laneA &
laneB &
wait
for n in zero_shot ft_lr5e-7 ft_lr1e-5 ft_lr5e-5 ft_lr1e-5_enc448; do
  echo "== $n"; grep -a -v calibration $RUNS/$n/train.log | cut -c1-260 | tail -8; grep -a calibration $RUNS/$n/train.log | head -3
done
for d in zero_flow poke_radius; do ln -sfn /home/user/outputs/$d $RUNS/$d; done
[ -d redteam/v2/probe/runs/p2_q64_lr15e-5 ] && ln -sfn /home/user/redteam/v2/probe/runs/p2_q64_lr15e-5 $RUNS/tiny_scratch_p2_q64_lr15e-5
for spec in "shortcut_rule_region_tol04 rule_region --tol 0.4" "shortcut_knn knn"; do
  set -- $spec; name=$1; kind=$2; shift 2
  mkdir -p $RUNS/$name
  printf '#!/bin/bash\nexec python /home/user/redteam/v2/shortcuts.py --kind %s --inputs "$1" --output "$2" %s\n' "$kind" "$*" > $RUNS/$name/predict.sh
  chmod +x $RUNS/$name/predict.sh
done
OUTPUTS_DIR=$RUNS TRAIN_SCORES_PATH=$P/scores_train_probe_ft.json bash scripts/evaluate_train.sh || echo "FAILED eval"
