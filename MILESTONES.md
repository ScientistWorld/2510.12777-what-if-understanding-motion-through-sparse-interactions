# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-23 03:28] - secondary_claims
- Verified the existing reproduction state against the paper and implementation requirements.
- Confirmed the compact FPT preserves the paper's core computation: sparse poke/query tokens, query-causal attention, image cross-attention, and full-covariance GMM motion distributions trained by NLL.
- Confirmed completed GPU job `88ad4d6c-059` produced current-code results for the core and large-motion synthetic articulated settings.
- `validate.py --compare` passes, including method/eval separation and artifact-based scoring checks.

### [2026-06-23 03:28] - core_claim_plus
- Continuation audit reset the active milestone one level below the prior `secondary_claims` claim.
- Found and documented that synthetic benchmark targets in `reference.json` are local non-paper targets retained for compatibility with the provided validator.
- Prepared a CPU test job to verify `scripts/evaluate.sh` standalone inside the managed container using existing artifacts.

## Stop Justification
- Pending continuation audit job before restoring `secondary_claims`.
