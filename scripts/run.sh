#!/bin/bash
# Job script. Current job: second smoke test of the hardened gym (small scale:
# 20k-scene pool, 4000-step reference), see redteam/v2/run_audit.sh.
# Output: redteam/v2/smoke/.
set -e
cd /home/user
rm -rf redteam/v2/smoke
mkdir -p redteam/v2/smoke
SMOKE=1 bash redteam/v2/run_audit.sh 2>&1 | tee redteam/v2/smoke/audit.log
