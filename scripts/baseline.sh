#!/bin/bash
# Install the simple baselines as benchmark submissions (no training needed):
#   outputs/zero_flow/predict.sh, outputs/poke_radius/predict.sh
# They are scored like any other submission by scripts/evaluate*.sh.
#
# Usage: bash scripts/baseline.sh [outputs_dir]

set -e
cd /home/user
OUT="${1:-outputs}"
for kind in zero_flow poke_radius; do
  mkdir -p "$OUT/$kind"
  cat > "$OUT/$kind/predict.sh" <<SH
#!/bin/bash
# Benchmark entry point: predict.sh <inputs.pt> <outputs.pt>
exec python /home/user/baseline/simple_baselines.py --kind $kind --inputs "\$1" --output "\$2"
SH
  chmod +x "$OUT/$kind/predict.sh"
done
echo "baselines installed under $OUT/"
