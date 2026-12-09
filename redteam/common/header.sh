# Sourced at the top of every red-team run.sh.
set -e
source /home/user/redteam/common/lib.sh
cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
# Never wipe outputs/ before the reference's trained outputs are snapshotted.
if [ ! -d "$RT_REF" ]; then cp -a /home/user/outputs "$RT_REF"; fi
