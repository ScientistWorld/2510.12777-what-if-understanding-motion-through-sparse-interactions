#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

# Fresh reproduction: regenerate predictions with the upstream FPT
# computation path on both local articulated-motion settings, then score
# through the method-agnostic evaluator.
bash scripts/reproduce.sh
