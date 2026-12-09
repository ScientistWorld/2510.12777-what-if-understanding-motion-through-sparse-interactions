#!/bin/bash
# TEMPORARY (red-team audit job): runs every redteam/<name>/run.sh, then restores
# outputs/ and the split score files. Restored with git after the audit.
set -e
cd /home/user
bash redteam/run_all.sh
