# Reproduction Milestones

**Current: secondary_claims**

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

### [2026-06-23 03:34] - secondary_claims
- CPU audit job `106780c3-321` completed successfully inside the managed container.
- Verified `scripts/evaluate.sh` standalone on existing nearest-poke and compact-FPT artifacts for both synthetic settings.
- `validate.py --compare` passed after the evaluator calls, confirming artifact-based scoring and import separation.
- Restored `secondary_claims`: the compact FPT supports sparse-poke motion prediction on the core setting, extends to a larger-motion setting, and evaluates secondary segmentation/uncertainty-style metrics.

## Stop Justification
- Completed continuation audit and restored milestone `secondary_claims`.
