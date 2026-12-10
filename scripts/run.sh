#!/bin/bash
# Job script. Current job: full audit of the hardened gym (reference = released
# FPT-Base fine-tuned on the training generator; seeds, better / weaker
# variants, shortcuts, hidden test + visible split, rank table), see
# redteam/v2/run_audit.sh. Resumable (jobs can be preempted).
set -e
cd /home/user
mkdir -p redteam/v2
bash redteam/v2/run_audit.sh 2>&1 | tee -a redteam/v2/audit.log
