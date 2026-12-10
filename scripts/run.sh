#!/bin/bash
# Job script: reproduce the reference end to end (see scripts/reproduce.sh):
# training pool -> baselines -> fine-tune the released FPT-Base (reference) ->
# visible-split and hidden-test scoring -> validate.
# The audit of the hardened gym (variants, shortcuts, rank table) is
# redteam/v2/run_audit.sh.
set -e
cd /home/user
bash scripts/reproduce.sh
