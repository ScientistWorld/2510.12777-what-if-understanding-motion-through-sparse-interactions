#!/bin/bash
# Hidden test: score every submission on disk.
#
#   bash scripts/evaluate_test.sh        (no arguments)
#
# Every outputs/<name>/predict.sh is run on test inputs that only eval/test/
# can build; the answers are rebuilt in memory after each submission returns.
# scoring/scores_test.json is rewritten from scratch (nothing in it survives).

set -e
cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
SCORES="${TEST_SCORES_PATH:-scoring/scores_test.json}"
mkdir -p "$(dirname "$SCORES")"
rm -f "$SCORES"
python eval/test/evaluate.py --outputs-dir "${OUTPUTS_DIR:-outputs}" --scores "$SCORES"
