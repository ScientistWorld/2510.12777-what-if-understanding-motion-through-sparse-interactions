# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-23 03:28] - secondary_claims
- Verified the existing reproduction state against the paper and implementation requirements.
- Confirmed the compact FPT preserves the paper's core computation: sparse poke/query tokens, query-causal attention, image cross-attention, and full-covariance GMM motion distributions trained by NLL.
- Confirmed completed GPU job `88ad4d6c-059` produced current-code results for the core and large-motion synthetic articulated settings.
- `validate.py --compare` passes, including method/eval separation and artifact-based scoring checks.

## Stop Justification
- Completed at milestone `secondary_claims`.
