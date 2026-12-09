#!/bin/bash
# Job script. Current job: configuration probe of the reference (visible split
# only), see redteam/v2/probe.sh. Output: redteam/v2/probe/.
set -e
cd /home/user
# resumable: finished configurations are skipped (jobs can be preempted)
mkdir -p redteam/v2/probe
bash redteam/v2/probe.sh 2>&1 | tee -a redteam/v2/probe/probe.log
