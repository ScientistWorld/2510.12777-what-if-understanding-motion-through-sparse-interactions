#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: run directories provide predictions.pt with pred_flow,
# pred_std, seg_score, and benchmark metadata (eval_seed, eval_n, flow_scale).
# Evaluation reconstructs labels from data/ and MUST write scoring/scores.json
# nested by experiment/method.
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh outputs/fpt_synthetic fpt synthetic_articulated_core
#
# Called from run.sh after training, or independently.

set -e

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"

mkdir -p scoring

RUN_DIR="${1:-outputs/fpt_synthetic}"
METHOD_NAME="${2:-compact_fpt}"
EXPERIMENT="${3:-synthetic_articulated_core}"

python eval/evaluate_articulated.py \
  --run-dir "$RUN_DIR" \
  --method-name "$METHOD_NAME" \
  --experiment "$EXPERIMENT" \
  --scores scoring/scores.json
