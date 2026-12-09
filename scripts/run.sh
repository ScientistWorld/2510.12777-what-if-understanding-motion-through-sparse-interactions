#!/bin/bash
# Job script. Current job: smoke test of the hardened gym (tiny scale), see
# redteam/v2/run_audit.sh. Output: redteam/v2/smoke/.
set -e
cd /home/user
mkdir -p redteam/v2/smoke
SMOKE=1 bash redteam/v2/run_audit.sh 2>&1 | tee redteam/v2/smoke/audit.log
