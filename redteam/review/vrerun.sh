#!/bin/bash
# Review rerun on one GPU, from a copy of the final code (data/ bound read-only).
cd /home/user; export PYTHONPATH=/home/user
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
for spec in "vref_s3 --seed 3" "venc448_s3 --seed 3 --enc-image-size 448" "vprobe_one_poke_s3 --seed 3 --n-pokes 1"; do
  set -- $spec; n=$1; shift; mkdir -p outputs/$n
  python method/fpt_reproduction/train.py --out-dir outputs/$n --device cuda:0 "$@" > outputs/$n/train.log 2>&1
done
# vprobe_one_poke_s3: with one poke per training example, the only query group is the one
# conditioned on zero pokes, so the model is fine-tuned without ever seeing a poke.
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vvariants_test.json
