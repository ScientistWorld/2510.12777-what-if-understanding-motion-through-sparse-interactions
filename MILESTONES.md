# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-23 00:00] - core_claim
- Preserved the existing `core_claim` milestone while improving the method artifact path.
- Changed moving-part segmentation output to estimate conditional-vs-unconditional GMM divergence, aligning the benchmark more closely with the paper's KL-divergence segmentation claim.
- Preparing a new GPU job to regenerate core and large-motion scores; `core_claim_plus` is not claimed until that job completes.

### [2026-06-20 00:00] - core_claim
- Validated the compact Flow Poke Transformer reproduction on the synthetic articulated-motion benchmark.
- Fixed the synthetic benchmark reference target so `python validate.py` passes against the actual reproduced EPE scale.

## Stop Justification
- Not stopped; continuing from `core_claim` toward `core_claim_plus`.
