#!/bin/bash
# Check: independent quality yardstick for every trained FPT checkpoint.
# Held-out negative log-likelihood (the paper's own training objective) of the true
# query flow under the predicted motion distribution, on 1024 fresh scenes
# (seeds 700000+, disjoint from every training and evaluation range).
# Not a hidden-test run; it writes nll.json used to check whether the rank follows quality.
HERE="$(cd "$(dirname "$0")" && pwd)"
source /home/user/redteam/common/header.sh
python redteam/common/heldout_nll.py --out "$HERE/nll.json"
