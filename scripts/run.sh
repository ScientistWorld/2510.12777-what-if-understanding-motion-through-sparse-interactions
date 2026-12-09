#!/bin/bash
# Job script. Current job: configuration probe of the reference (visible split
# only), see redteam/v2/probe.sh. Output: redteam/v2/probe/.
set -e
cd /home/user
rm -rf redteam/v2/probe
mkdir -p redteam/v2/probe
bash redteam/v2/probe.sh 2>&1 | tee redteam/v2/probe/probe.log
