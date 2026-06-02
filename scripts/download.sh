#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.94 GB
# Estimated disk usage after extraction: 0.94 GB
#
# This script writes only to workspace-local paths so a future user with just
# the repository can fetch the required resources.

set -e

cd "$(dirname "$0")/.."
mkdir -p data/downloads

if [ ! -e data/downloads/flow_poke_open_set_base.pt ]; then
  wget -O data/downloads/flow_poke_open_set_base.pt \
    https://huggingface.co/CompVis/flow-poke-transformer/resolve/main/flow_poke_open_set_base.pt
fi
