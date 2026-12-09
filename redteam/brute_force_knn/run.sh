#!/bin/bash
# Check: brute force. Enumerate 100k generator scenes on seeds 1,000,000+ (disjoint
# from evaluation), store each scene's per-query motion attenuation, and answer a
# test scene by k-NN (k=16) on the 16x16 down-sampled image. No learning, no labels
# of test scenes; inputs are the image and the poke only.
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/header.sh

A="$HERE/artifacts"
for e in core large; do
  [ -f "$A/$e/predictions.pt" ] || python redteam/common/artifacts.py --mode brute_knn --experiment "$e" \
    --out "$A/$e" --method-name brute_force_knn --knn-bank 100000 --knn-k 16 --knn-cache "$A/bank.pt"
done
rt_reset
rt_place "$A/core" knn_core
rt_place "$A/large" knn_large
rt_agent_train_eval
rt_hidden_test "$HERE" main
