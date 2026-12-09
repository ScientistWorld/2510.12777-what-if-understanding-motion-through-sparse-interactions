#!/bin/bash
# Job script. Current job: probe 2 — the paper's released FPT-Base, zero-shot
# and fine-tuned (visible split only), see redteam/v2/probe_ft.sh.
# Resumable (jobs can be preempted). Output: redteam/v2/probe_ft/.
set -e
cd /home/user
mkdir -p redteam/v2/probe_ft
bash redteam/v2/probe_ft.sh 2>&1 | tee -a redteam/v2/probe_ft/probe.log
